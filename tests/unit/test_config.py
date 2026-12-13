import pytest

from plastisight.config import (
    CONFIG_DIR,
    config_hash,
    deep_merge,
    load_config,
    load_yaml,
    parse_override,
    resolve_path,
)


def test_deep_merge_nested_and_does_not_mutate():
    base = {"a": 1, "b": {"x": 1, "y": 2}}
    over = {"b": {"y": 3}, "c": 4}
    merged = deep_merge(base, over)
    assert merged == {"a": 1, "b": {"x": 1, "y": 3}, "c": 4}
    assert base == {"a": 1, "b": {"x": 1, "y": 2}}  # unchanged


def test_deep_merge_non_dict_replaces_dict():
    assert deep_merge({"a": {"x": 1}}, {"a": 5}) == {"a": 5}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("seed=7", {"seed": 7}),
        ("detector.imgsz=960", {"detector": {"imgsz": 960}}),
        ("flag=true", {"flag": True}),
        ("name=abc", {"name": "abc"}),
        ("alpha=0.05", {"alpha": 0.05}),
        ("empty=", {"empty": ""}),
    ],
)
def test_parse_override(text, expected):
    assert parse_override(text) == expected


@pytest.mark.parametrize("bad", ["noequals", "=5", "..=1"])
def test_parse_override_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_override(bad)


def test_base_config_has_required_keys():
    cfg = load_config()
    for key in ("seed", "device", "paths", "deterministic"):
        assert key in cfg
    assert isinstance(cfg["seed"], int)


def test_load_config_layers_files_and_overrides(tmp_path):
    stage = tmp_path / "stage.yaml"
    stage.write_text("seed: 1\nstage:\n  lr: 0.1\n")
    cfg = load_config(stage, overrides=["stage.lr=0.01"])
    assert cfg["seed"] == 1
    assert cfg["stage"]["lr"] == 0.01
    assert cfg["device"] == "auto"  # still comes from base.yaml


def test_load_yaml_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_yaml(tmp_path / "missing.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError):
        load_yaml(bad)
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert load_yaml(empty) == {}


def test_config_hash_ignores_key_order_but_not_values():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_resolve_path_is_absolute():
    cfg = load_config()
    p = resolve_path(cfg, "data_dir")
    assert p.is_absolute()
    assert p.parent == CONFIG_DIR.parent
