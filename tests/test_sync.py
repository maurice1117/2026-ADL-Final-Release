"""Pack / unpack tests: round trip, size limit, weights, tampering, path traversal, newer manifest."""
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from adlresearch import sync

MOCK = Path(__file__).parent / "fixtures" / "mock_run_p1"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "lab" / "R010"
    (d / "analysis").mkdir(parents=True)
    (d / "markets" / "e0_m0").mkdir(parents=True)
    (d / "adapter").mkdir()
    (d / "manifest.json").write_text(json.dumps({"run_id": "R010", "written_at": "2026-12-09T10:00:00+00:00"}))
    (d / "scores.jsonl").write_text('{"a": 1}\n')
    (d / "standings.json").write_text("{}")
    (d / "analysis" / "agent_markets.csv").write_text("x\n")
    (d / "analysis" / "excerpts").mkdir()
    (d / "analysis" / "excerpts" / "F1.md").write_text("e\n")
    (d / "markets" / "e0_m0" / "transcript.jsonl").write_text("t\n")
    (d / "adapter" / "adapter_model.safetensors").write_bytes(b"\x00" * 100)
    (d / "adapter" / "adapter_config.json").write_text("{}")
    (d / "notes.txt").write_text("not whitelisted")
    return d


def raw_tar(path: Path, members: list[tuple[str, bytes]], sums: dict[str, str] | None = None,
            extra_infos: list[tarfile.TarInfo] | None = None):
    sums = sums if sums is not None else {n: hashlib.sha256(b).hexdigest() for n, b in members}
    with tarfile.open(path, "w:gz") as t:
        for n, b in [(sync.SUMS_NAME, ("".join(f"{h}  {n}\n" for n, h in sums.items())).encode())] + members:
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
        for ti in extra_infos or []:
            t.addfile(ti)
    return path


def test_round_trip_hashes_identical(run, tmp_path):
    arc = tmp_path / "x.tar.gz"
    r = sync.pack([run], arc)
    assert "R010/manifest.json" in r.included and "R010/analysis/excerpts/F1.md" in r.included
    assert not any("notes.txt" in m or "transcript" in m or "adapter" in m for m in r.included)
    dest = tmp_path / "local_runs"
    sync.unpack(arc, dest)
    want = {k: v for k, v in tree(run).items() if k in {m.split("/", 1)[1] for m in r.included}}
    assert tree(dest / "R010") == want and len(want) == 5


def test_include_transcripts(run, tmp_path):
    r = sync.pack([run], tmp_path / "x.tar.gz", include_transcripts=True)
    assert "R010/markets/e0_m0/transcript.jsonl" in r.included


def test_oversize_excluded_and_listed_and_weights_never(run, tmp_path, capsys):
    (run / "analysis" / "turns.csv").write_bytes(b"x" * (2 * 1024 * 1024))
    arc = tmp_path / "x.tar.gz"
    assert sync.main(["pack", str(run), "--out", str(arc), "--max-file-mb", "1"]) == 0
    out = capsys.readouterr().out
    assert "EXCLUDED R010/analysis/turns.csv" in out and "limit 1 MB" in out
    assert "adapter_model.safetensors" in out and "never packed" in out
    with tarfile.open(arc) as t:
        names = t.getnames()
    assert "R010/analysis/turns.csv" not in names
    assert not any(n.endswith(".safetensors") for n in names)
    assert not any("adapter" in n for n in names)


def test_safetensors_in_whitelisted_place_still_excluded(run, tmp_path):
    (run / "analysis" / "w.safetensors").write_bytes(b"x")
    r = sync.pack([run], tmp_path / "x.tar.gz")
    assert "R010/analysis/w.safetensors" not in r.included


def test_tampered_file_rejected_and_nothing_written(run, tmp_path):
    arc = tmp_path / "x.tar.gz"
    sync.pack([run], arc)
    with tarfile.open(arc) as t:
        members = [(m.name, t.extractfile(m).read()) for m in t.getmembers()]
    sums = {n: h for h, n in (l.split("  ") for l in dict(members)[sync.SUMS_NAME].decode().splitlines())}
    bad = [(n, b + b"evil" if n == "R010/scores.jsonl" else b) for n, b in members if n != sync.SUMS_NAME]
    tampered = raw_tar(tmp_path / "bad.tar.gz", bad, sums=sums)
    dest = tmp_path / "runs"
    with pytest.raises(sync.SyncError, match="checksum mismatch"):
        sync.unpack(tampered, dest)
    assert not dest.exists()


def test_missing_sums_or_uncovered_member_rejected(tmp_path):
    p = tmp_path / "a.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        ti = tarfile.TarInfo("R/x.txt")
        ti.size = 1
        t.addfile(ti, io.BytesIO(b"x"))
    with pytest.raises(sync.SyncError, match=sync.SUMS_NAME):
        sync.unpack(p, tmp_path / "runs")
    q = raw_tar(tmp_path / "b.tar.gz", [("R/x.txt", b"x"), ("R/y.txt", b"y")], sums={"R/x.txt": sha_b(b"x")})
    with pytest.raises(sync.SyncError, match="not covered"):
        sync.unpack(q, tmp_path / "runs")


def sha_b(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "R010/../../evil.txt",
                                  "C:/evil.txt", "R010\\..\\evil.txt"])
def test_path_traversal_rejected(tmp_path, name):
    arc = raw_tar(tmp_path / "t.tar.gz", [(name, b"pwn")])
    dest = tmp_path / "runs"
    with pytest.raises(sync.SyncError, match="unsafe path"):
        sync.unpack(arc, dest)
    assert not dest.exists() and not (tmp_path / "evil.txt").exists()


def test_symlink_member_rejected(tmp_path):
    ln = tarfile.TarInfo("R010/link")
    ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
    arc = raw_tar(tmp_path / "t.tar.gz", [("R010/a.txt", b"a")], extra_infos=[ln])
    with pytest.raises(sync.SyncError, match="not a regular file"):
        sync.unpack(arc, tmp_path / "runs")


def test_newer_local_manifest_refused_older_overwritten(run, tmp_path):
    arc = tmp_path / "x.tar.gz"
    sync.pack([run], arc)
    dest = tmp_path / "runs"
    (dest / "R010").mkdir(parents=True)
    local = dest / "R010" / "manifest.json"
    local.write_text(json.dumps({"run_id": "R010", "written_at": "2026-12-09T11:00:00+00:00"}))
    with pytest.raises(sync.SyncError, match="newer"):
        sync.unpack(arc, dest)
    assert json.loads(local.read_text())["written_at"].startswith("2026-12-09T11")
    assert not (dest / "R010" / "scores.jsonl").exists()               # nothing written
    local.write_text(json.dumps({"run_id": "R010", "written_at": "2026-12-09T09:00:00+00:00"}))
    sync.unpack(arc, dest)
    assert json.loads(local.read_text())["written_at"].startswith("2026-12-09T10")
    sync.unpack(arc, dest)                                               # same time: idempotent


def test_pack_is_deterministic_and_cli(run, tmp_path, capsys):
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    sync.pack([run], a)
    sync.pack([run], b)
    assert a.read_bytes() == b.read_bytes()
    assert sync.main(["unpack", str(a), "--runs-dir", str(tmp_path / "r")]) == 0
    assert sync.main(["pack", str(tmp_path / "nope"), "--out", str(tmp_path / "z.tar.gz")]) == 1


def test_duplicate_names_and_empty(tmp_path, run):
    other = tmp_path / "elsewhere" / "R010"
    other.mkdir(parents=True)
    with pytest.raises(sync.SyncError, match="share the name"):
        sync.pack([run, other], tmp_path / "x.tar.gz")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(sync.SyncError, match="nothing to pack"):
        sync.pack([empty], tmp_path / "y.tar.gz")


def test_mock_fixture_round_trip(tmp_path):
    arc = tmp_path / "m.tar.gz"
    r = sync.pack([MOCK], arc)
    assert "mock_run_p1/manifest.json" in r.included and "mock_run_p1/scores.jsonl" in r.included
    assert not any("/markets/" in m for m in r.included)
    sync.unpack(arc, tmp_path / "runs")
    assert sha(tmp_path / "runs" / "mock_run_p1" / "manifest.json") == sha(MOCK / "manifest.json")
