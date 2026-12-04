"""Train a model from a Config and measure it on the validation rows."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import fingerprint, load_split, xy


def build_model(cfg):
    if cfg.model == "logreg":
        # The inputs have very different scales, so scale them first.
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=cfg.C, max_iter=cfg.max_iter)
        )
    return RandomForestClassifier(n_estimators=cfg.n_estimators, random_state=cfg.seed)


def score(model, x, y, threshold):
    """Measures for the "runs empty" class (label 1), at the warning threshold."""
    chance = model.predict_proba(x)[:, 1]
    pred = (chance >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "missed": int(fn),  # ran empty, but no warning
        "false_alarms": int(fp),  # warning, but did not run empty
        "empty_stations": int(tp + fn),  # how many really ran empty
    }


def train(cfg):
    """Fit on the training rows. Return the model, validation metrics and data id."""
    splits = load_split(cfg.seed)
    x_train, y_train = xy(splits["train"])
    model = build_model(cfg).fit(x_train, y_train)
    x_val, y_val = xy(splits["validation"])
    metrics = score(model, x_val, y_val, cfg.threshold)
    val_metrics = {f"val_{k}": v for k, v in metrics.items()}
    return model, val_metrics, fingerprint(x_train, y_train)


def baseline(cfg):
    """The most-common-label baseline, scored on the same validation rows."""
    splits = load_split(cfg.seed)
    x_train, y_train = xy(splits["train"])
    model = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    x_val, y_val = xy(splits["validation"])
    metrics = score(model, x_val, y_val, cfg.threshold)
    return {f"val_{k}": v for k, v in metrics.items()}


def score_test(model, cfg):
    """Score the test rows. Call this once, for the model you have chosen."""
    x_test, y_test = xy(load_split(cfg.seed)["test"])
    metrics = score(model, x_test, y_test, cfg.threshold)
    return {f"test_{k}": v for k, v in metrics.items()}
