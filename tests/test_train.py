from stationwatch.config import Config
from stationwatch.train import baseline, train


def test_same_config_gives_identical_metrics_and_fingerprint():
    cfg = Config(seed=3)
    _, metrics_a, data_a = train(cfg)
    _, metrics_b, data_b = train(cfg)
    assert metrics_a == metrics_b  # identical, not just close
    assert data_a == data_b


def test_model_beats_the_baseline_on_recall():
    cfg = Config()
    _, metrics, _ = train(cfg)
    base = baseline(cfg)
    assert base["val_recall"] == 0.0  # it never warns
    assert metrics["val_recall"] > base["val_recall"] + 0.3
    assert metrics["val_precision"] >= cfg.min_precision  # passes the guardrail
