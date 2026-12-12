import gzip
import hashlib
import json
import sys
import types

import pytest

from sft import config as C, train as T
from sft.l1_samples import eval_points, load_l1_samples, val_subset


def _sample(i, n=1000):
    return {"id": f"s{i}", "tools": [], "messages": [{"role": "user", "content": "x"}],
            "target": {"role": "assistant", "tool_calls": []}, "meta": {"tokens": {"total": n}}}


def make_dir(tmp_path, n_train=40, n_val=80, tamper=False):
    out = {}
    for split, n in (("train", n_train), ("val", n_val)):
        p = tmp_path / f"{split}.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(_sample(f"{split}{i}", 5000 + i)) + "\n")
        out[split] = {"sha256": "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()}
    if tamper:
        out["val"]["sha256"] = "sha256:" + "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps({"outputs": out}), encoding="utf-8")
    return tmp_path


def test_load_ok(tmp_path):
    tr, va, files = load_l1_samples(make_dir(tmp_path))
    assert len(tr) == 40 and len(va) == 80 and set(files) == {"train", "val"}
    assert set(tr[0]) == {"id", "tools", "messages", "target", "n_tokens"} and tr[0]["n_tokens"] == 5000


def test_hash_mismatch_raises(tmp_path):
    with pytest.raises(ValueError, match="sha256"):
        load_l1_samples(make_dir(tmp_path, tamper=True))


def test_val_subset_deterministic():
    val = [{"id": f"v{i}"} for i in range(297)]
    a, ha = val_subset(val)
    b, hb = val_subset(list(reversed(val)))
    assert len(a) == 60 and a == b and ha == hb
    assert len(val_subset(val[:10])[0]) == 10


def test_eval_points():
    assert eval_points(440) == [0, 220, 440]
    assert eval_points(1) == [0, 1]
    assert eval_points(0) == [0]


def test_plan_l1(tmp_path):
    tr, va, _ = load_l1_samples(make_dir(tmp_path))
    spec = C.make_run_spec(C.load_config(C.DEFAULT_CONFIG.parent / "sft_l1.json"), "buyer", "full")
    plan = T.build_plan_l1(spec, tr, va)
    s = plan["summary"]
    assert s["planned_tokens"] == sum(x["n_tokens"] for x in tr)
    assert s["val_samples"] == 60 and plan["eval_points"] == [0, s["total_steps"] // 2, s["total_steps"]]


def test_both_dirs_rejected(tmp_path):
    with pytest.raises(SystemExit) as e:
        T.main(["--role", "buyer", "--mode", "full", "--prepared-dir", "a", "--samples-dir", "b",
                "--out", str(tmp_path)])
    assert e.value.code == 2


def test_dry_run_samples_dir(tmp_path, capsys):
    d = make_dir(tmp_path)
    cfg = C.DEFAULT_CONFIG.parent / "sft_l1.json"
    assert T.main(["--role", "buyer", "--mode", "full", "--samples-dir", str(d), "--config", str(cfg),
                   "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert '"val_samples": 60' in out and "val_subset_hash" in out and "planned_tokens" in out


def test_restore_rng_sets_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: calls.setdefault("cuda", s))
    st = torch.get_rng_state()
    T.restore_rng({"torch": st, "cuda": ["fake"]})
    assert calls["cuda"] == ["fake"]
    calls.clear()
    T.restore_rng({"torch": st, "cuda": None})
    assert not calls
