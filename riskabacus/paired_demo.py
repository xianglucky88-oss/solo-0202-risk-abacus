"""Runnable demo for paired roster alarm calibration.

Run::

    python3 -m riskabacus.paired_demo
"""

from __future__ import annotations

import math
import random
import time

from .paired_calibration import evaluate_batch, evaluate_receipts


def run() -> None:
    # Exact hand-checkable case: two independent non-overlapping devices at p=1/2.
    known = evaluate_batch(
        {
            "revision": "paired-demo-known",
            "class_offsets": {"left-class": 0.0, "right-class": 0.0},
            "devices": {
                "L": {"base_probability": "1/2", "class": "left-class"},
                "R": {"base_probability": "1/2", "class": "right-class"},
            },
            "windows": [
                {"window_id": "known-left", "observation": "left", "left": ["L"], "right": ["R"]}
            ],
        }
    )
    assert known.status == "valid"
    assert math.isclose(known.loss, math.log(4.0), rel_tol=0, abs_tol=1e-15)
    assert math.isclose(known.gradients["left-class"], -0.5, abs_tol=1e-14)
    assert math.isclose(known.gradients["right-class"], 0.5, abs_tol=1e-14)

    # Full overlap makes the coarse comparison deterministic; a left report has
    # zero support and turns the whole batch into +infinity with no gradient.
    zero = evaluate_batch(
        {
            "class_offsets": {"shared": 0.4},
            "devices": {"S": {"base_probability": "1/2", "class": "shared"}},
            "windows": [
                {"window_id": "tie", "observation": "tie", "left": ["S"], "right": ["S"]},
                {"window_id": "bad-left", "observation": "left", "left": ["S"], "right": ["S"]},
            ],
        }
    )
    assert zero.status == "zero_support"
    assert math.isinf(zero.loss) and zero.gradients is None
    assert zero.zero_support_window_ids == ["bad-left"]

    # Deterministic representative-shaped batch: at most 20 non-fixed devices
    # per window, mixed overlap/no-overlap/full-overlap patterns, and receipts
    # regrouped in two different ways.
    rng = random.Random(424242)
    class_count = 12
    class_ids = [f"class-{i}" for i in range(class_count)]
    devices = {}
    receipts = []
    observations = {}
    started = time.perf_counter()
    for w in range(300):
        wid = f"demo-W{w:04d}"
        n = rng.randint(4, 20)
        ids = [f"{wid}-D{i}" for i in range(n)]
        for i, device_id in enumerate(ids):
            devices[device_id] = {
                "base_probability": rng.choice(["1/5", "1/4", "1/2", "2/3", "4/5"]),
                "class": class_ids[i % class_count],
            }
        pattern = w % 3
        if pattern == 0:
            left = list(ids)
            right = list(ids)
            outcome = "tie"
        elif pattern == 1:
            cut = rng.randint(1, n - 1)
            left = ids[:cut]
            right = ids[cut:]
            outcome = rng.choice(["left", "right", "tie"])
        else:
            shared = ids[: rng.randint(1, max(1, n // 3))]
            rest = [d for d in ids if d not in shared]
            cut = rng.randint(1, len(rest) - 1)
            left = rest[:cut] + shared
            right = rest[cut:] + shared
            outcome = rng.choice(["left", "right", "tie"])
        observations[wid] = outcome
        receipts.append({"window_id": wid, "side": "left", "complete": True, "members": left})
        receipts.append({"window_id": wid, "side": "right", "complete": True, "members": right})

    offsets = {category: rng.uniform(-0.7, 0.7) for category in class_ids}
    version = {
        "revision": "paired-demo-representative",
        "devices": devices,
        "class_offsets": offsets,
    }
    grouped = evaluate_receipts(
        receipts, version=version, observations=observations, strategy="by_window"
    )
    joined = evaluate_receipts(
        receipts, version=version, observations=observations, strategy="by_side"
    )
    elapsed = time.perf_counter() - started
    assert grouped.status == joined.status == "valid"
    assert grouped.complete_window_ids == joined.complete_window_ids
    assert grouped.zero_support_window_ids == joined.zero_support_window_ids == []
    assert math.isclose(grouped.loss, joined.loss, rel_tol=1e-13, abs_tol=1e-13)
    for category in class_ids:
        assert math.isclose(
            grouped.gradients[category],
            joined.gradients[category],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    print(
        "paired_calibration PASS "
        f"(known NLL={known.loss:.12f}; representative windows=300, "
        f"classes={class_count}, receipt build+2 regroupings={elapsed * 1000:.1f} ms, "
        f"loss={grouped.loss:.12f})"
    )


if __name__ == "__main__":
    run()
