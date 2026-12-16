"""CI quality gate: retrieval metrics of the default retriever against minimums.

    uv run python -m evals.gate

Retrieval only (no generation, no judge) and query vectors from the committed embedding
cache: no paid call. Fails (exit 1) when a metric falls below `eval_gate_min` in
src/config.py, or when anything would cost money.
"""

from __future__ import annotations

import sys
from typing import Any

from evals.run import run_eval, save_report
from src.config import Settings, get_settings
from src.costs import CostTracker


def failures(summary: dict[str, Any], minimums: dict[str, float]) -> list[str]:
    problems = []
    for metric, minimum in sorted(minimums.items()):
        value = summary.get(metric)
        if not isinstance(value, float) or value < minimum:
            problems.append(f"{metric} = {value} (minimum {minimum})")
    return problems


def main(settings: Settings | None = None) -> int:
    s = settings or get_settings()
    # Budget 0: an uncached query would need the embeddings API; fail instead of paying.
    tracker = CostTracker("evals.gate", s.model_copy(update={"budget_per_run_usd": 0.0}))
    report = run_eval(s, s.retriever, generation=False, tracker=tracker)
    path = save_report(report, s)
    summary = report["summary"]
    for metric, minimum in sorted(s.eval_gate_min.items()):
        print(f"{metric:10} {summary.get(metric)!s:>20}  minimum {minimum}")
    print(f"Saved {path}")
    problems = failures(summary, s.eval_gate_min)
    if problems:
        print("Quality gate FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"Quality gate passed ({s.retriever}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
