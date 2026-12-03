import pytest

from stationwatch.config import Config, load_config


def test_defaults_are_valid():
    cfg = load_config(environ={})
    assert cfg.model == "logreg" and cfg.seed == 7


@pytest.mark.parametrize(
    "environ, overrides, expected_seed",
    [
        ({}, None, 1),  # file only
        ({"STATIONWATCH_SEED": "2"}, None, 2),  # environment beats file
        ({"STATIONWATCH_SEED": "2"}, {"seed": 3}, 3),  # override beats environment
    ],
)
def test_precedence_file_then_env_then_override(
    tmp_path, environ, overrides, expected_seed
):
    f = tmp_path / "c.yaml"
    f.write_text("model: forest\nseed: 1\n")
    cfg = load_config(f, overrides, environ=environ)
    assert cfg.model == "forest"  # from the file, never overridden
    assert cfg.seed == expected_seed
    assert isinstance(cfg.seed, int)


def test_bad_values_fail_loudly(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model: svm\n")
    with pytest.raises(ValueError, match="model must be"):
        load_config(f, environ={})
    with pytest.raises(ValueError, match="positive"):
        load_config(overrides={"C": -1}, environ={})
    with pytest.raises(ValueError, match="threshold"):
        Config(threshold=1.5)


def test_typo_in_yaml_is_rejected(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("sead: 3\n")
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(f, environ={})
