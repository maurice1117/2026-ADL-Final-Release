import pytest

from sft.throughput import ALLOC_CONF, ThroughputGuard, set_alloc_conf


def test_alloc_conf_respects_an_existing_choice():
    env = {}
    assert set_alloc_conf(env) == ALLOC_CONF and env["PYTORCH_CUDA_ALLOC_CONF"] == ALLOC_CONF
    env = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}
    assert set_alloc_conf(env) == "max_split_size_mb:512"


def test_guard_replays_r082_smoke():
    # R082 smoke tok/s per step (runs/R082/train_log.jsonl): 14 normal steps, then the WSL spill
    r082 = [1383, 1394, 1398, 1385, 1407, 1402, 1432, 1404, 1397, 1401, 1408, 1410, 1409, 1420, 189, 79]
    # expected (computed in Python): median(first 5) = 1394; trip line 0.3 x 1394 = 418.2;
    # steps 1-14 are all > 418.2, step 15 (189) is the first below it
    g = ThroughputGuard()
    trips = [i + 1 for i, v in enumerate(r082) if g.observe(v)]
    assert g.ref == 1394 and trips[0] == 15


def test_guard_ignores_normal_jitter_and_resumes_with_saved_ref():
    g = ThroughputGuard()
    assert all(g.observe(v) is None for v in [1400, 1300, 1500, 1350, 1450, 600, 1400])   # 600 > 0.3 x 1400
    g2 = ThroughputGuard(ref=1400)                     # resumed run: reference restored from the checkpoint
    assert g2.observe(300) and g2.observe(500) is None


def test_guard_rejects_bad_settings():
    with pytest.raises(ValueError):
        ThroughputGuard(ratio=1.5)
