from stationwatch.tracking import RunLog


def test_run_log_records_and_finds_best(tmp_path):
    log = RunLog(tmp_path)
    assert log.best() is None
    log.record({"C": 1}, {"val_recall": 0.5}, "d1")
    log.record({"C": 10}, {"val_recall": 0.6}, "d1")
    assert len(log.runs()) == 2
    assert log.best()["params"]["C"] == 10
    assert log.runs()[0]["data_id"] == "d1"
