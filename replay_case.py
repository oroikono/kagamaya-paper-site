"""Replay scores and support correctness from the bundled two-row archived excerpt."""
import json
import math
from pathlib import Path

case = json.loads(Path(__file__).with_name("case.json").read_text(encoding="utf-8"))
truth = set(case["ground_truth_support"])
scores = {}
for row in case["views"]:
    assert row["status"] == "IDENTIFIED"
    margin = min(1 - row["residual"] / 0.025, 1 - row["condition"] / 10000)
    score = 10 + max(-4, min(4, margin)) - 0.001 * row["cost"] / 417792
    assert math.isclose(score, row["score"], rel_tol=0, abs_tol=1e-12)
    scores[row["id"]] = score
    exact = set(row["support"]) == truth
    print(f"{row['id']} {row['frames']} frames, {row['modes']} test modes, "
          f"residual={row['residual']:.6f}, score={score:.6f}, "
          f"exact support={'yes' if exact else 'no'}")
print(f"Higher-scoring view of the two: {max(scores, key=scores.get)}")
