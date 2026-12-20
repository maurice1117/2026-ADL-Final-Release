"""NEXT_PHASE_01 ticket 03: the optional ``ta_anchors`` setting of an experiment config.

Regression: a config that does not set it must materialize exactly as before (economy copy, dump, hash).
"""
import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml

from adlresearch import BudgetLedger, check_launch
from adlresearch import materialize as mz
from adlresearch.config import config_hash, load_config
from adlresearch.registry import FrozenRegistry

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "experiments" / "frozen_registry.json"


@pytest.fixture
def out_root():
    r = f"materialized/_pytest_{uuid.uuid4().hex[:8]}"
    yield r
    shutil.rmtree(REPO / r, ignore_errors=True)


def _materialize(cfg_file, out_root, tmp_path):
    cfg = load_config(REPO / cfg_file)
    plan = check_launch(cfg, ledger=BudgetLedger(tmp_path / "ledger"), registry=FrozenRegistry(REGISTRY, base_dir=REPO),
                        base_dir=REPO)
    return cfg, plan, mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root)


def _old_economy(cfg, plan, m):
    """The economy copy exactly as materialize built it before the ta_anchors option existed."""
    econ = yaml.safe_load((REPO / "configs/economy.yaml").read_text(encoding="utf-8"))
    sides = {"sellers": [], "buyers": []}
    sides[f"{cfg.role}s"] = [m.agents[0]["folder"].rsplit("/", 2)[0] + "/*"]
    econ["name"] = f"{cfg.run_id}_{cfg.role}"
    econ["seed"] = cfg.seed
    econ["market_count"] = "max"
    econ["rotate"] = cfg.rotate
    econ["repeats"] = 1
    econ["save_trajectories"] = True
    econ["personas_per_student"] = mz.PERSONAS_PLAYED
    econ.setdefault("market", {}).setdefault("schema", {})["items"] = plan.artifacts["item_list"]["path"]
    econ["agents"] = {**(econ.get("agents") or {}), "student": sides}
    return econ


@pytest.mark.parametrize("cfg_file", ["experiments/R010_seller.yaml", "experiments/R093a_l1_market.yaml"])
def test_unset_ta_anchors_changes_nothing(cfg_file, out_root, tmp_path):
    cfg, plan, m = _materialize(cfg_file, out_root, tmp_path)
    assert cfg.ta_anchors is None and "ta_anchors" not in cfg.model_dump(mode="json")
    written = yaml.safe_load(m.economy_path.read_text(encoding="utf-8"))
    assert written == _old_economy(cfg, plan, m)
    base = yaml.safe_load((REPO / "configs/economy.yaml").read_text(encoding="utf-8"))
    assert written["ta_anchors"] == base["ta_anchors"]                   # the base economy's own value
    assert mz.expected_seats(m)["ta_anchors"] == mz.TA_ANCHORS == 3


def test_config_hash_of_committed_runs_is_unchanged():
    """R093a / R093b manifests recorded their config_hash before the field existed; it still matches."""
    for rid in ("R093a", "R093b"):
        mp = REPO / "runs" / rid / "manifest.json"
        if not mp.is_file():
            pytest.skip(f"{mp} (not in git) is not present")
        cfg = load_config(REPO / f"experiments/{rid}_l1_market.yaml")
        assert json.loads(mp.read_text(encoding="utf-8"))["config_hash"] == config_hash(cfg)


def test_false_ta_anchors_is_written_and_expects_no_ta_sellers(out_root, tmp_path):
    cfg, plan, m = _materialize("experiments/R096_seller_persona.yaml", out_root, tmp_path)
    assert cfg.ta_anchors is False and cfg.model_dump(mode="json")["ta_anchors"] is False
    assert yaml.safe_load(m.economy_path.read_text(encoding="utf-8"))["ta_anchors"] is False
    exp = mz.expected_seats(m, students=5)
    assert (exp["ta_anchors"], exp["markets_per_economy"], exp["per_market"]) == (0, 1, 5)
    # an explicit argument still wins over the config
    m2 = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root, ta_anchors=True)
    assert yaml.safe_load(m2.economy_path.read_text(encoding="utf-8"))["ta_anchors"] is True


def test_default_economy_would_give_ten_markets_not_five(out_root, tmp_path):
    """The reason for the option (plan §2.2 vs the engine default): with ta_anchors true the engine adds 3 TA sellers,
    8 sellers need 2 partitions, and 5 rotations make 10 markets. 5 seats + 3 anchors = 8 > 5 seats per market."""
    cfg, plan, m = _materialize("experiments/R096_seller_persona.yaml", out_root, tmp_path)
    m = mz.materialize(cfg, plan, repo_root=REPO, out_root=out_root, ta_anchors=True)
    r = mz._engine(m, ["--dry-run"])
    assert r.returncode == 0
    n_seats, n_anchor, per_market = 5, mz.TA_ANCHORS, 5
    parts = -(-(n_seats + n_anchor) // per_market)                        # ceil(8 / 5) = 2
    assert len(mz.parse_plan(r.stdout)) == parts * 5 == 10
