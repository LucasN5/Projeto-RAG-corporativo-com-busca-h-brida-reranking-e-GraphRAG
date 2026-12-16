from evals.gate import failures

MINIMUMS = {"recall@5": 0.60, "mrr": 0.51}


def test_passes_when_every_metric_meets_its_minimum() -> None:
    assert failures({"recall@5": 0.641, "mrr": 0.51, "recall@10": 0.1}, MINIMUMS) == []


def test_reports_each_metric_below_minimum() -> None:
    problems = failures({"recall@5": 0.55, "mrr": 0.40}, MINIMUMS)
    assert problems == ["mrr = 0.4 (minimum 0.51)", "recall@5 = 0.55 (minimum 0.6)"]


def test_missing_metric_fails() -> None:
    assert failures({"recall@5": 0.9}, MINIMUMS) == ["mrr = None (minimum 0.51)"]
