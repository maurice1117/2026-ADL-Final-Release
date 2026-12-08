"""CPU-only tests for the SFT package: config rules, adapter check, planning, metadata, dry run."""
import importlib.util
import json
import shutil
import struct
from pathlib import Path

import pytest

from marketdata.preprocess import PreprocessConfig, preprocess, write_outputs
from sft import adapter_check, config as C, metadata, planning, train as T, vllm_check
from sft.prefix_check import check_samples

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = {r: ROOT / "agents" / "example_student" / r / "checkpoint" for r in ("seller", "buyer")}
TOOLS = [{"type": "function", "function": {"name": "wait", "description": "", "parameters": {
    "type": "object", "properties": {}, "required": [], "additionalProperties": False}}}]


# ------------------------------------------------------------------ helpers ---

def write_safetensors(path, names, rank=16):
    header, off = {}, 0
    for n in names:
        shape = [rank, 8] if "lora_A" in n else [8, rank]
        size = shape[0] * shape[1] * 2
        header[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + size]}
        off += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * off)


def good_names(prefix="base_model.model.model.layers", mods=("self_attn.q_proj", "mlp.up_proj")):
    return [f"{prefix}.{i}.{m}.lora_{ab}.weight" for i in range(2) for m in mods for ab in "AB"]


def make_adapter(tmp_path, names=None, cfg_patch=None, rank=16, extra=None, name="ad"):
    d = tmp_path / name
    d.mkdir()
    cfg = json.loads((EXAMPLE["seller"] / "adapter_config.json").read_text())
    cfg.update(r=rank, lora_alpha=2 * rank)
    cfg.update(cfg_patch or {})
    (d / "adapter_config.json").write_text(json.dumps(cfg))
    write_safetensors(d / "adapter_model.safetensors", names or good_names(), rank)
    for f in extra or []:
        (d / f).write_text("x")
    return d


def make_record(rid, role="seller", n_turns=4):
    sysmsg = (f"You are an agent.\n\nOnly the last 6 turns are shown.\n"
              "<<<PERSONA_SECTION>>>\np\n<<<END_PERSONA_SECTION>>>")
    msgs = [{"role": "system", "content": sysmsg}]
    for t in range(1, n_turns + 1):
        msgs.append({"role": "user", "content": json.dumps({"round": t})})
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": f"c{t}", "type": "function", "function": {"name": "wait", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{t}", "content": '{"ok": true}'})
    return {"id": rid, "role": role, "tools": TOOLS, "messages": msgs,
            "outcome": {"end": "deal", "price": 1.0, "qty": 1, "profit": 1.0,
                        "seller_turns_used": 3, "buyer_turns_used": None}}


@pytest.fixture
def prepared(tmp_path):
    recs = [make_record(f"p{i // 4:02d}-{i:08x}") for i in range(80)]
    out = tmp_path / "prepared"
    write_outputs(preprocess(recs, PreprocessConfig()), out)
    return out


# ------------------------------------------------------------------ config ---

def test_default_config_is_the_fixed_plan_values():
    c = C.load_config()
    assert (c.r, c.lora_alpha, c.lora_dropout, c.lr, c.lr_scheduler, c.warmup_ratio, c.epochs,
            c.batch_tokens, c.max_len, c.seed) == (16, 32, 0.05, 1e-4, "cosine", 0.03, 1, 32768, 16384, 0)
    assert not c.use_dora and "lm_head" not in c.target_modules


@pytest.mark.parametrize("patch,needle", [
    ({"r": 64}, "rank"), ({"r": 0}, "rank"), ({"use_dora": True}, "DoRA"),
    ({"target_modules": ["q_proj", "lm_head"]}, "forbidden"),
    ({"target_modules": ["q_proj", "embed_tokens"]}, "forbidden"),
    ({"target_modules": ["visual.blocks.0.attn.qkv"]}, "forbidden"),
    ({"target_modules": ["fc1"]}, "not one of"), ({"target_modules": []}, "empty"),
    ({"base_model": "Qwen/Qwen3-8B"}, "base_model"), ({"max_len": 32768}, "max_len"),
    ({"batch_tokens": 1000}, "batch_tokens"), ({"lr_scheduler": "linear"}, "cosine"),
])
def test_violating_config_rejected(patch, needle):
    d = {**C.load_config().to_dict(), **patch}
    with pytest.raises(C.ConfigRejected) as e:
        C.config_from_dict(d)
    assert needle in str(e.value)


def test_unknown_key_rejected_and_roles_modes():
    with pytest.raises(C.ConfigRejected):
        C.config_from_dict({"r": 16, "use_liger": True})
    cfg = C.load_config()
    with pytest.raises(C.ConfigRejected):
        C.make_run_spec(cfg, "judge", "smoke")
    with pytest.raises(C.ConfigRejected):
        C.make_run_spec(cfg, "seller", "huge")
    s = C.make_run_spec(cfg, "seller", "smoke")
    assert (s.max_records, s.max_steps) == (64, 30)
    assert C.make_run_spec(cfg, "buyer", "full").max_steps is None


def test_config_hash_stable_and_sensitive():
    s = C.make_run_spec(C.load_config(), "seller", "smoke")
    assert C.config_hash(s) == C.config_hash(C.make_run_spec(C.load_config(), "seller", "smoke"))
    assert C.config_hash(s) != C.config_hash(C.make_run_spec(C.load_config(), "buyer", "smoke"))


# ------------------------------------------------------------------ adapter check ---

@pytest.mark.parametrize("role", ["seller", "buyer"])
def test_example_adapters_pass(role):
    rep = adapter_check.check_adapter(EXAMPLE[role])
    assert rep.ok, rep.errors
    assert rep.info["naming"] == "model.layers" and rep.info["rank"] == 1


def test_good_adapter_with_language_model_naming(tmp_path):
    d = make_adapter(tmp_path, good_names("base_model.model.model.language_model.layers"))
    rep = adapter_check.check_adapter(d)
    assert rep.ok and rep.info["naming"] == "model.language_model.layers" and rep.info["rank"] == 16


@pytest.mark.parametrize("kw,needle", [
    (dict(rank=64, cfg_patch={}), "rank"),
    (dict(cfg_patch={"use_dora": True}), "DoRA"),
    (dict(cfg_patch={"base_model_name_or_path": "Qwen/Qwen3-8B"}), "base_model"),
    (dict(cfg_patch={"modules_to_save": ["lm_head"]}), "modules_to_save"),
    (dict(cfg_patch={"target_modules": ["q_proj", "lm_head"]}), "lm_head"),
    (dict(names=good_names() + ["base_model.model.lm_head.lora_A.weight",
                                "base_model.model.lm_head.lora_B.weight"]), "lm_head"),
    (dict(names=good_names("base_model.model.visual.blocks")), "vision"),
    (dict(names=good_names("base_model.model.decoder.blocks")), "weight names"),
    (dict(names=["only.some.tensor"]), "lora_A"),
    (dict(extra=["README.md"]), "unexpected files"),
])
def test_bad_adapters_rejected(tmp_path, kw, needle):
    rep = adapter_check.check_adapter(make_adapter(tmp_path, **kw))
    assert not rep.ok and any(needle in e for e in rep.errors), rep.errors


def test_missing_files(tmp_path):
    (tmp_path / "e").mkdir()
    assert not adapter_check.check_adapter(tmp_path / "e").ok
    d = make_adapter(tmp_path)
    (d / "adapter_model.safetensors").unlink()
    (d / "adapter_model.bin").write_text("x")
    assert any("safetensors" in e for e in adapter_check.check_adapter(d).errors)


def test_agrees_with_official_check_submission(tmp_path):
    spec = importlib.util.spec_from_file_location("official_check", ROOT / "scripts" / "check_submission.py")
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    cases = [EXAMPLE["seller"], make_adapter(tmp_path, name="a"), make_adapter(tmp_path, rank=64, name="b"),
             make_adapter(tmp_path, cfg_patch={"use_dora": True}, name="c"),
             make_adapter(tmp_path, names=good_names("base_model.model.visual.blocks"), name="d")]
    for ck in cases:
        rep = off.Report()
        off.check_lora(ck, "seller", rep)
        mine = adapter_check.check_adapter(ck)
        assert bool(rep.errors) == (not mine.ok), (ck, rep.errors, mine.errors)


def test_cli_exit_codes(tmp_path):
    assert adapter_check.main([str(EXAMPLE["seller"])]) == 0
    assert adapter_check.main([str(make_adapter(tmp_path, rank=64))]) == 1


# ------------------------------------------------------------------ planning ---

def test_plan_is_deterministic_and_complete():
    recs = [{"id": str(i), "samples": [{"turn": t, "n_tokens": 1000 + 700 * ((i + t) % 5)} for t in range(10)]}
            for i in range(20)]
    refs = planning.sample_refs(recs)
    a = planning.plan_steps(refs, 32768, seed=0)
    assert a == planning.plan_steps(refs, 32768, seed=0)
    assert a != planning.plan_steps(refs, 32768, seed=1)
    flat = [r for s in a for r in s]
    assert sorted(flat) == sorted(refs)                       # every sample exactly once
    assert all(sum(r[2] for r in s) >= 32768 for s in a[:-1])
    assert all(sum(r[2] for r in s[:-1]) < 32768 for s in a)  # a step closes as soon as it is full


def test_max_len_filter_and_warmup():
    recs = [{"id": "a", "samples": [{"turn": 0, "n_tokens": 100}, {"turn": 1, "n_tokens": 99999}]}]
    assert len(planning.sample_refs(recs, 16384)) == 1
    assert planning.warmup_steps(30, 0.03) == 1 and planning.warmup_steps(1000, 0.03) == 30


# ------------------------------------------------------------------ entry point (dry run) ---

def run_main(prepared, tmp_path, *extra, role="seller", mode="smoke"):
    return T.main(["--role", role, "--mode", mode, "--prepared-dir", str(prepared),
                   "--out", str(tmp_path / "out"), "--allow-approx-tokens", "--dry-run", *extra])


def test_dry_run_smoke_plan(prepared, tmp_path, capsys):
    assert run_main(prepared, tmp_path) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["train_records"] == 64 and out["plan"]["total_steps"] >= 1
    assert out["spec"]["max_steps"] == 30 and len(out["config_hash"]) == 64


def test_dry_run_rejects_bad_config_file(prepared, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**C.load_config().to_dict(), "r": 64, "use_dora": True}))
    assert run_main(prepared, tmp_path, "--config", str(bad)) == 2
    assert "CONFIG REJECTED" in capsys.readouterr().err


def test_refuses_approximate_token_data(prepared, tmp_path):
    assert T.main(["--role", "seller", "--mode", "smoke", "--prepared-dir", str(prepared),
                   "--out", str(tmp_path), "--dry-run"]) == 2


def test_smoke_needs_enough_records(tmp_path):
    out = tmp_path / "p"
    write_outputs(preprocess([make_record(f"p{i // 4:02d}-{i:08x}") for i in range(20)], PreprocessConfig()), out)
    with pytest.raises(ValueError, match="needs 64"):
        run_main(out, tmp_path)


# ------------------------------------------------------------------ metadata / finish ---

def test_finish_writes_complete_metadata(prepared, tmp_path):
    spec = C.make_run_spec(C.load_config(), "seller", "smoke")
    train, val, stats, files = T.load_inputs(prepared, "seller")
    plan = T.build_plan(spec, train, val)
    dh, dfiles = T.data_fingerprint(files, stats)
    adapter = tmp_path / "out" / "adapter"
    shutil.copytree(EXAMPLE["seller"], adapter)
    st = {"step": 30, "tokens": 900000, "train_s": 300.0, "wall_s": 360.0, "peak_gb": 31.5,
          "val": [{"step": 0, "val_loss": 1.2}, {"step": 30, "val_loss": 0.4}]}
    md, rep = T.finish(spec, plan, {"state": st, "kernels": {"enabled": True}, "adapter": adapter},
                       out_dir=tmp_path / "out", data_hash=dh, data_files=dfiles, repo_dir=ROOT)
    assert rep.ok
    saved = json.loads((tmp_path / "out" / "metadata.json").read_text())
    assert all(k in saved for k in metadata.REQUIRED_FIELDS)
    assert saved["role"] == "seller" and saved["steps"] == 30 and saved["val_loss"]["final"] == 0.4
    assert saved["safetensors_sha256"] == metadata.sha256_file(adapter / "adapter_model.safetensors")
    assert saved["gpu_h"] == pytest.approx(0.1) and saved["tokens_per_s"] == 3000.0
    assert saved["data_hash"] == dh and len(saved["config_hash"]) == 64
    assert sorted(p.name for p in adapter.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]


def test_write_metadata_requires_fields(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        metadata.write_metadata(tmp_path, {"schema": metadata.SCHEMA})


# ------------------------------------------------------------------ losses ---

def test_chunked_ce_matches_full_ce_and_gradients():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from sft.losses import chunked_ce_sum, shift_for_loss
    g = torch.Generator().manual_seed(0)
    L, H, V = 50, 16, 97
    hid = torch.randn(L, H, generator=g, requires_grad=True)
    w = torch.randn(V, H, generator=g, requires_grad=True)
    labels = torch.randint(0, V, (L,), generator=g)
    labels[:30] = -100
    h, y = shift_for_loss(hid, labels)
    s, n = chunked_ce_sum(h, w, y, chunk=4)
    ref = F.cross_entropy((h @ w.t()).float(), y, ignore_index=-100, reduction="sum")
    assert n == int((y != -100).sum()) and torch.allclose(s, ref, atol=1e-4)
    gh, gw = torch.autograd.grad(s, [hid, w])
    hid2, w2 = hid.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    h2, y2 = shift_for_loss(hid2, labels)
    ref2 = F.cross_entropy(h2 @ w2.t(), y2, ignore_index=-100, reduction="sum")
    gh2, gw2 = torch.autograd.grad(ref2, [hid2, w2])
    assert torch.allclose(gh, gh2, atol=1e-4) and torch.allclose(gw, gw2, atol=1e-4)


# ------------------------------------------------------------------ prefix check / vllm check ---

class FakeTok:
    def __init__(self, mismatch):
        self.mismatch = mismatch

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        s = "".join(f"<{m['role']}>{m.get('content') or json.dumps(m.get('tool_calls'))}\n" for m in messages)
        if add_generation_prompt:
            return s + "<assistant>"
        return s.replace("<assistant>", "<assistant><think></think>") if self.mismatch and \
            messages[-1]["role"] == "assistant" else s.rstrip("\n") + "\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 255 for c in text]}


def test_prefix_check_reports_mismatch_and_ok(prepared):
    from sft.prefix_check import gather_samples
    samples = gather_samples(prepared, 10)
    assert len(samples) == 10
    bad = check_samples(FakeTok(True), samples)
    assert bad["mismatches"] and "diff_at" in bad["mismatches"][0]


def test_rename_adapter_and_api_messages(tmp_path):
    n = vllm_check.rename_adapter(EXAMPLE["seller"], tmp_path / "r")
    assert n > 0
    hdr = adapter_check.read_safetensors_header(tmp_path / "r" / "adapter_model.safetensors")
    assert all("model.language_model.layers." in k for k in hdr)
    assert adapter_check.check_adapter(tmp_path / "r").ok
    msgs = vllm_check.to_api_messages([{"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "wait", "arguments": {"a": 1}}}]}])
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'


def _choice(content="", calls=()):
    return {"message": {"content": content, "tool_calls": [
        {"function": {"name": n, "arguments": a}} for n, a in calls]}}


def test_vllm_evaluate_pass_and_fail():
    ok = vllm_check.parse_choice(_choice(calls=[("wait", "{}")]), TOOLS)
    junk = vllm_check.parse_choice(_choice("hello"), TOOLS)
    badcall = vllm_check.parse_choice(_choice(calls=[("nope", "{}")]), TOOLS)
    unparsable = vllm_check.parse_choice(_choice(calls=[("wait", "{oops")]), TOOLS)
    assert ok["parsed"] and not junk["parsed"] and not badcall["parsed"] and not unparsable["parsed"]
    assert vllm_check.evaluate([junk, junk], [ok, ok])["passed"]
    same = vllm_check.evaluate([ok, ok], [ok, ok])
    assert not same["passed"] and "not applied" in same["problems"][0]
    assert not vllm_check.evaluate([ok, ok], [junk, junk])["passed"]


# ------------------------------------------------------------------ independence ---

def test_sft_package_does_not_import_research_toolkit():
    for f in (Path(T.__file__).parent).glob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "import adlresearch" not in text and "from adlresearch" not in text, f
        assert "import adlmarket" not in text and "from adlmarket" not in text, f
