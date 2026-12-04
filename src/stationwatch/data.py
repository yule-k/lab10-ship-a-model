"""Load the bike data, split it once, and fingerprint the training rows."""

import hashlib

import numpy as np
from bike_data import FEATURES, TARGET, make_station_hours
from sklearn.model_selection import train_test_split


def load_split(seed):
    """Return train, validation and test rows (60/20/20), stratified by the label."""
    df = make_station_hours()  # default arguments, so everyone has the same rows
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return {"train": train, "validation": val, "test": test}


def xy(df):
    """Split a table into the inputs (x) and the label (y) as numpy arrays."""
    return df[FEATURES].to_numpy(dtype=float), df[TARGET].to_numpy()


def fingerprint(*arrays):
    """A short SHA-256 of the exact numbers in the arrays."""
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()[:16]
