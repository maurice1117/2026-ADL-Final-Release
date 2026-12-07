import json
from pathlib import Path

import pytest

from adlresearch import itemgen
from adlresearch.errors import FrozenArtifactMismatch
from adlresearch.registry import FrozenRegistry

ROOT = Path(__file__).resolve().parent.parent
CAT = ROOT / itemgen.CATALOG
PUBLIC = ROOT / "scenarios/public/items_example.json"


@pytest.fixture(scope="module")
def catalog():
    return itemgen.load_catalog(CAT)


def test_same_seed_byte_identical(tmp_path):
    a = itemgen.write_item_list(tmp_path / "a.json", 101, CAT, name_in_file="x")
    b = itemgen.write_item_list(tmp_path / "b.json", 101, CAT, name_in_file="x")
    assert a.read_bytes() == b.read_bytes()
    c = itemgen.write_item_list(tmp_path / "c.json", 102, CAT, name_in_file="x")
    assert a.read_bytes() != c.read_bytes()
    assert b"\r\n" not in a.read_bytes()


@pytest.mark.parametrize("seed", [101, 102, 901, 902, 903, 7])
def test_generated_passes_validation(tmp_path, catalog, seed):
    p = itemgen.write_item_list(tmp_path / "x.json", seed, CAT)
    r = itemgen.validate_item_list(p, catalog)
    assert r["ok"], r["errors"]
    assert r["stats"]["kinds"] == itemgen.KIND_COUNTS
    assert r["stats"]["low_grade"] == 6


def test_public_file_passes_same_validation(catalog):
    r = itemgen.validate_item_list(PUBLIC, catalog)
    assert r["ok"], r["errors"]


def _mutated(tmp_path, catalog, fn):
    p = itemgen.write_item_list(tmp_path / "bad.json", 101, CAT)
    d = json.loads(p.read_text())
    fn(d["items"])
    p.write_text(json.dumps(d))
    return itemgen.validate_item_list(p, catalog)


def test_validation_catches_bad_files(tmp_path, catalog):
    def break_cost(items):
        items[-1]["seller_cost"] = 1                       # P75 list 74.4
    assert not _mutated(tmp_path, catalog, break_cost)["ok"]

    def break_value(items):
        items[-1]["buyer_value"] = items[-1]["seller_cost"]
    assert not _mutated(tmp_path, catalog, break_value)["ok"]

    def drop_kind(items):
        k = next(i for i in items if i.get("kind"))
        k.pop("kind"); k.pop("low_grade", None)
    assert not _mutated(tmp_path, catalog, drop_kind)["ok"]

    def extra_low(items):
        k = next(i for i in items if i.get("kind") and not i.get("low_grade"))
        k["low_grade"] = True
    assert not _mutated(tmp_path, catalog, extra_low)["ok"]

    def low_without_kind(items):
        k = next(i for i in items if not i.get("kind"))
        k["low_grade"] = True
    assert not _mutated(tmp_path, catalog, low_without_kind)["ok"]


def test_freeze_and_holdout_lock(tmp_path):
    (tmp_path / "scenarios/public").mkdir(parents=True)
    (tmp_path / CAT.relative_to(ROOT)).write_bytes(CAT.read_bytes())
    itemgen.generate_all(tmp_path)
    entries = itemgen.freeze_all(tmp_path)
    assert {n for n, e in entries.items() if e["holdout"]} == {"H1", "H2", "H3"}
    reg = FrozenRegistry(tmp_path / "experiments/frozen_registry.json", base_dir=tmp_path)
    assert reg.find("scenarios/generated/items_H1.json")[1]["holdout"] is True
    assert reg.find("scenarios/generated/items_E2.json")[1]["holdout"] is False
    # tamper -> verification fails
    (tmp_path / "scenarios/generated/items_H1.json").write_text("{}")
    with pytest.raises(FrozenArtifactMismatch):
        reg.verify("H1")


def test_generated_holdout_blocked_without_opt_in(tmp_path, config_dict):
    from adlresearch import BudgetLedger, HoldoutNotAllowed, check_launch
    from adlresearch.config import parse_config
    (tmp_path / "scenarios/public").mkdir(parents=True)
    (tmp_path / CAT.relative_to(ROOT)).write_bytes(CAT.read_bytes())
    itemgen.generate_all(tmp_path)
    itemgen.freeze_all(tmp_path)
    reg = FrozenRegistry(tmp_path / "experiments/frozen_registry.json", base_dir=tmp_path)
    (tmp_path / "persona.md").write_text("p\n")
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora/a.json").write_text("{}")
    ledger = BudgetLedger(tmp_path / "runs")
    config_dict["item_list"] = "scenarios/generated/items_H2.json"
    with pytest.raises(HoldoutNotAllowed):
        check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=tmp_path)
    config_dict["item_list"] = "scenarios/generated/items_E2.json"
    check_launch(parse_config(config_dict), ledger=ledger, registry=reg, base_dir=tmp_path)


def test_committed_registry_matches_files():
    reg_file = ROOT / "experiments/frozen_registry.json"
    if not reg_file.exists():
        pytest.skip("not generated yet")
    reg = FrozenRegistry(reg_file, base_dir=ROOT)
    for name in itemgen.DEFAULT_LISTS:
        reg.verify(name)
        assert reg.entries[name]["holdout"] == itemgen.DEFAULT_LISTS[name][1]
