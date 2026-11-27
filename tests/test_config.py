import yaml

from src.config import ROOT, fingerprint, load_config


def test_smoke_config_inherits_default():
    default = load_config(ROOT / "configs" / "default.yaml")
    smoke = load_config(ROOT / "configs" / "smoke.yaml")
    assert smoke["models"] == default["models"]
    assert smoke["variants"] == default["variants"]
    assert smoke["dataset"]["eval_per_class"] == 2
    assert smoke["dataset"]["url"] == default["dataset"]["url"]
    assert smoke["paths"]["results_dir"] != default["paths"]["results_dir"]


def test_nested_override(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"a": {"x": 1, "y": 2}, "b": [1, 2]}))
    (tmp_path / "child.yaml").write_text(yaml.safe_dump({"base": "base.yaml", "a": {"y": 3}}))
    assert load_config(tmp_path / "child.yaml") == {"a": {"x": 1, "y": 3}, "b": [1, 2]}


def test_fingerprint_tracks_only_selected_keys():
    cfg = {"seed": 0, "dataset": {"n": 1}, "other": 1}
    base = fingerprint(cfg, ["seed", "dataset"])
    assert fingerprint({**cfg, "other": 2}, ["seed", "dataset"]) == base
    assert fingerprint({**cfg, "seed": 1}, ["seed", "dataset"]) != base
