"""Command line: train one model, or run the whole sweep and write reports/.

python -m stationwatch.cli --config configs/base.yaml
python -m stationwatch.cli --config configs/base.yaml --model forest
python -m stationwatch.cli --config configs/base.yaml --sweep
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import load_config
from .tracking import RunLog, git_commit
from .train import baseline, score_test, train

# The candidates. If two tie exactly, the first one in this list wins.
GRID = [
    {"model": "logreg", "C": 0.01},
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "logreg", "C": 10.0},
    {"model": "forest", "n_estimators": 50},
    {"model": "forest", "n_estimators": 100},
    {"model": "forest", "n_estimators": 300},
]
REPORTS = Path("reports")


def label(cfg):
    if cfg.model == "logreg":
        return f"logreg C={cfg.C}"
    return f"forest n_estimators={cfg.n_estimators}"


def run_sweep(cfg):
    log = RunLog(cfg.tracking_dir)
    commit = git_commit()
    rows = []  # one row per run, for reports/results.csv

    def record(name, run_cfg, metrics, data_id, note):
        run_id = log.record(run_cfg.as_dict(), metrics, data_id, note)
        row = {
            "run_id": run_id,
            "candidate": name,
            "note": note,
            "seed": run_cfg.seed,
            "data_id": data_id,
            "git_commit": commit,
        }
        row.update({k: round(v, 4) for k, v in metrics.items()})
        rows.append(row)
        print(
            f"{name:<24} seed {run_cfg.seed}  recall {metrics['val_recall']:.3f}"
            f"  precision {metrics['val_precision']:.3f}"
        )

    # 1. The baseline, on the same validation rows as the models.
    _, _, data_id = train(cfg)
    base = baseline(cfg)
    record("baseline", cfg, base, data_id, "baseline")

    # 2. The sweep. Validation metrics only. Every run is written down.
    results = []
    for settings in GRID:
        run_cfg = replace(cfg, **settings)
        model, metrics, data_id = train(run_cfg)
        record(label(run_cfg), run_cfg, metrics, data_id, "sweep")
        results.append(
            {"cfg": run_cfg, "model": model, "metrics": metrics, "data_id": data_id}
        )

    # 3. Choose: keep runs that pass the precision guardrail, then highest recall.
    allowed = [r for r in results if r["metrics"]["val_precision"] >= cfg.min_precision]
    if not allowed:
        raise SystemExit(f"No candidate has val_precision >= {cfg.min_precision}")
    chosen = max(allowed, key=lambda r: r["metrics"]["val_recall"])
    print(f"chosen: {label(chosen['cfg'])}")

    # 4. Repeat the chosen settings on three seeds.
    seeds = [cfg.seed, cfg.seed + 1, cfg.seed + 2]
    recalls = []
    for seed in seeds:
        seed_cfg = replace(chosen["cfg"], seed=seed)
        _, metrics, data_id = train(seed_cfg)
        record(label(seed_cfg), seed_cfg, metrics, data_id, "seed check")
        recalls.append(metrics["val_recall"])
    spread = max(recalls) - min(recalls)

    # Candidates closer to the best recall than the seed spread are effectively tied.
    best = chosen["metrics"]["val_recall"]
    tied = [
        label(r["cfg"]) for r in allowed if best - r["metrics"]["val_recall"] <= spread
    ]

    # 5. Score the test rows once, for the chosen model only.
    test = score_test(chosen["model"], chosen["cfg"])
    print(f"test (scored once): {test}")

    REPORTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS / "results.csv", index=False)
    final = {
        "chosen": label(chosen["cfg"]),
        "chosen_settings": chosen["cfg"].as_dict(),
        "rule": (
            f"keep runs with val_precision >= {cfg.min_precision}, "
            "then highest val_recall; an exact tie goes to the first in the grid"
        ),
        "data_id": chosen["data_id"],
        "baseline_validation": base,
        "chosen_validation": chosen["metrics"],
        "seed_check": {
            "seeds": seeds,
            "val_recall": [round(r, 4) for r in recalls],
            "mean": round(sum(recalls) / len(recalls), 4),
            "min": round(min(recalls), 4),
            "max": round(max(recalls), 4),
        },
        "effectively_tied": tied,
        "test_scored_once": test,
    }
    (REPORTS / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("wrote reports/results.csv and reports/final.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="path to a YAML settings file")
    ap.add_argument("--model", choices=["logreg", "forest"])
    ap.add_argument("--C", type=float)
    ap.add_argument("--n-estimators", type=int, dest="n_estimators")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--sweep", action="store_true", help="run the whole sweep")
    args = ap.parse_args(argv)

    names = ("model", "C", "n_estimators", "seed", "threshold")
    overrides = {k: getattr(args, k) for k in names}
    try:
        cfg = load_config(args.config, overrides)
    except ValueError as err:
        raise SystemExit(f"Bad setting: {err}") from None

    if args.sweep:
        run_sweep(cfg)
        return

    # One run: validation metrics only. The test rows are not touched here.
    model, metrics, data_id = train(cfg)
    run_id = RunLog(cfg.tracking_dir).record(cfg.as_dict(), metrics, data_id)
    print(f"run {run_id} ({label(cfg)}): {metrics}")


if __name__ == "__main__":
    main()
