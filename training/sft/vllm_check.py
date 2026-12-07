"""vLLM load test of a trained adapter: does it take effect, and do tool calls parse?

    python -m sft.vllm_check --adapter <out>/adapter --model-dir <Qwen3.5-4B dir> \
        --prepared-dir <preprocess out> --role seller

Starts `vllm serve` (LoRA enabled, `--tool-call-parser qwen3_coder`, thinking off per request),
loads a copy of the adapter whose weight names are renamed `model.layers.` ->
`model.language_model.layers.` (what vLLM's multimodal Qwen3.5 class expects; the same rule as
configs/models.yaml `lora_rename`), then for N real prompts (greedy) compares base vs adapter
output and checks that the adapter's tool calls parse.  Exit 1 when the adapter has no effect or
too few tool calls parse.  Needs a GPU runtime with vllm installed; nothing here trains.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

RENAME = {"model.layers.": "model.language_model.layers."}


def rename_adapter(src: Path, dest: Path, rename: dict = RENAME) -> int:
    """Copy `src` to `dest`, renaming safetensors keys (header only).  Returns #renamed."""
    raw = (src / "adapter_model.safetensors").read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    out, changed = {}, 0
    for k, v in header.items():
        nk = k
        if k != "__metadata__":
            for old, new in rename.items():
                if old in k and new not in k:
                    nk = k.replace(old, new, 1)
                    break
        changed += nk != k
        out[nk] = v
    blob = json.dumps(out, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "adapter_config.json", dest / "adapter_config.json")
    with (dest / "adapter_model.safetensors").open("wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        f.write(raw[8 + n:])
    return changed


def to_api_messages(messages):
    """Training-side messages (tool-call arguments as dicts) -> OpenAI wire format (JSON strings)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": (
                tc["function"]["arguments"] if isinstance(tc["function"]["arguments"], str)
                else json.dumps(tc["function"]["arguments"]))}} for tc in m["tool_calls"]]
        out.append(m)
    return out


def parse_choice(choice: dict, tools: list) -> dict:
    """What the server returned for one prompt: text, parsed tool calls, whether they are valid."""
    msg = choice.get("message", {})
    names = {t["function"]["name"] for t in tools}
    calls, ok = [], bool(msg.get("tool_calls"))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
            valid = fn.get("name") in names and isinstance(args, dict)
        except ValueError:
            args, valid = None, False
        ok = ok and valid
        calls.append({"name": fn.get("name"), "arguments": args, "valid": valid})
    return {"content": msg.get("content") or "", "tool_calls": calls, "parsed": ok,
            "signature": json.dumps([msg.get("content") or "", calls], sort_keys=True)}


def evaluate(base: list, lora: list, min_parse_rate: float = 0.5) -> dict:
    """base / lora: lists of parse_choice results for the same prompts."""
    n = len(lora)
    differ = sum(b["signature"] != l["signature"] for b, l in zip(base, lora))
    parsed = sum(l["parsed"] for l in lora)
    res = {"n_prompts": n, "n_differ_from_base": differ, "n_tool_calls_parsed": parsed,
           "parse_rate": parsed / n if n else 0.0, "adapter_effective": differ > 0,
           "base_parse_rate": (sum(b["parsed"] for b in base) / n) if n else 0.0}
    res["passed"] = bool(n) and res["adapter_effective"] and res["parse_rate"] >= min_parse_rate
    problems = []
    if not res["adapter_effective"]:
        problems.append("adapter output is identical to base on every prompt: adapter not applied "
                        "(check lora_rename / weight names)")
    if res["parse_rate"] < min_parse_rate:
        problems.append(f"only {parsed}/{n} responses contain parseable tool calls (< {min_parse_rate:.0%})")
    res["problems"] = problems
    return res


def pick_prompts(prepared_dir, role: str, n: int, window_turns: int = 6):
    from marketdata.preprocess import iter_samples, load_prepared
    recs = load_prepared(Path(prepared_dir) / f"{role}_val.jsonl") or load_prepared(
        Path(prepared_dir) / f"{role}_train.jsonl")
    out = []
    for r in recs:
        samples = list(iter_samples(r, window_turns))
        out += samples[:: max(1, len(samples) // 3)][:3]
        if len(out) >= n:
            break
    return out[:n]


def _http(method, url, body=None, timeout=300):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def run(args) -> dict:
    work = Path(tempfile.mkdtemp(prefix="vllm_check_"))
    renamed = work / "adapter_renamed"
    n_renamed = rename_adapter(Path(args.adapter), renamed)
    port = args.port
    base_url = f"http://127.0.0.1:{port}"
    cmd = [args.vllm, "serve", str(args.model_dir), "--served-model-name", "base", "--host", "127.0.0.1",
           "--port", str(port), "--enable-lora", "--max-lora-rank", "32", "--max-loras", "1",
           "--gpu-memory-utilization", str(args.gpu_memory_utilization),
           "--max-model-len", str(args.max_model_len), "--enable-auto-tool-choice",
           "--tool-call-parser", "qwen3_coder"]
    env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    log = (work / "vllm.log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm exited early ({proc.returncode}); see {work / 'vllm.log'}\n"
                                   + (work / "vllm.log").read_text()[-3000:])
            try:
                if _http("GET", f"{base_url}/v1/models", timeout=5)[0] == 200:
                    break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > args.startup_timeout:
                raise TimeoutError("vllm did not start in time")
            time.sleep(5)
        st, txt = _http("POST", f"{base_url}/v1/load_lora_adapter",
                        {"lora_name": "sft", "lora_path": str(renamed)})
        if st != 200:
            raise RuntimeError(f"load_lora_adapter failed ({st}): {txt[:500]}")
        prompts = pick_prompts(args.prepared_dir, args.role, args.n)

        def ask(model, s):
            st, txt = _http("POST", f"{base_url}/v1/chat/completions", {
                "model": model, "messages": to_api_messages(s["messages"]), "tools": s["tools"],
                "temperature": 0.0, "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False}})
            if st != 200:
                raise RuntimeError(f"chat/completions failed ({st}): {txt[:500]}")
            return parse_choice(json.loads(txt)["choices"][0], s["tools"])

        base = [ask("base", s) for s in prompts]
        lora = [ask("sft", s) for s in prompts]
        res = evaluate(base, lora, args.min_parse_rate)
        res.update(renamed_keys=n_renamed, wall_s=round(time.time() - t0, 1),
                   examples=[{"id": s["id"], "base": b["content"][:200], "lora_calls": l["tool_calls"][:2],
                              "lora_content": l["content"][:200]} for s, b, l in list(zip(prompts, base, lora))[:3]])
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sft.vllm_check")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--min-parse-rate", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--vllm", default=shutil.which("vllm") or "vllm")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=24000)
    ap.add_argument("--startup-timeout", type=int, default=900)
    ap.add_argument("--out", default=None, help="write the result JSON here")
    a = ap.parse_args(argv)
    res = run(a)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if not res["passed"]:
        print("VLLM CHECK FAILED: " + "; ".join(res["problems"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
