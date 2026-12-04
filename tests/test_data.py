from stationwatch.data import fingerprint, load_split, xy


def test_split_sizes_and_no_overlap():
    parts = load_split(7)
    sizes = [len(parts[name]) for name in ("train", "validation", "test")]
    assert sizes == [3600, 1200, 1200]
    train = set(parts["train"].index)
    val = set(parts["validation"].index)
    test = set(parts["test"].index)
    assert not train & val
    assert not train & test
    assert not val & test


def test_split_keeps_the_share_of_empty_stations():
    parts = load_split(7)
    for name in ("train", "validation", "test"):
        share = parts[name]["runs_empty"].mean()
        assert abs(share - 0.25) < 0.01


def test_same_seed_same_fingerprint_different_seed_different():
    a = fingerprint(*xy(load_split(7)["train"]))
    b = fingerprint(*xy(load_split(7)["train"]))
    c = fingerprint(*xy(load_split(8)["train"]))
    assert a == b
    assert a != c
