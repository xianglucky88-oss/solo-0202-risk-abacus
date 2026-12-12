#!/usr/bin/env python3
"""Deterministic acceptance and latency check for paired alarm calibration.

This is a delivery verification script, not part of the library API.  It builds
the two representative receipt batches described in the work order:

* same window shape with at most 20 non-fixed devices per window and few classes;
* an equal-size batch with many more classes.

It also checks the edge identities (full overlap, no overlap, fixed endpoints,
incomplete receipts and zero support) and compares the two regrouping methods.

Usage:
    python3 tools/acceptance_paired.py [--windows 1000] [--deadline-seconds 5]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from riskabacus.paired_calibration import (  # noqa: E402
    evaluate_batch,
    evaluate_receipts,
)


def _device(id_: str, probability: str, category: str) -> dict[str, Any]:
    return {"base_probability": probability, "class": category}


def generate_receipt_batch(
    *,
    name: str,
    windows: int,
    max_nonfixed: int,
    class_count: int,
    seed: int,
    incomplete_rate: float = 0.02,
) -> dict[str, Any]:
    rng = random.Random(seed)
    class_ids = [f"class-{i:03d}" for i in range(class_count)]
    probabilities = ["0.1", "1/4", "1/3", "0.4", "1/2", "3/5", "2/3", "0.75", "0.9"]
    devices: dict[str, dict[str, str]] = {}
    receipts: list[dict[str, Any]] = []
    observations: dict[str, str] = {}
    complete_ids: list[str] = []
    incomplete_ids: list[str] = []

    for w in range(windows):
        window_id = f"{name}-W{w:05d}"
        pattern = w % 3
        n_nonfixed = rng.randint(max(4, max_nonfixed // 2), max_nonfixed)
        device_ids = [f"{window_id}-D{i:02d}" for i in range(n_nonfixed)]
        for i, device_id in enumerate(device_ids):
            devices[device_id] = _device(
                device_id,
                rng.choice(probabilities),
                class_ids[i % class_count] if class_count > 1 else class_ids[0],
            )

        # Fixed endpoint devices are present in every pattern.  The two fixed
        # exclusive alarm devices (+1 and -1) cancel in D; a shared fixed
        # alarm checks duplicate endpoint handling.
        fixed_left = f"{window_id}-FIXED-L-1"
        fixed_right = f"{window_id}-FIXED-R-1"
        fixed_shared = f"{window_id}-FIXED-S-1"
        devices[fixed_left] = _device(fixed_left, "1", "fixed-alarm")
        devices[fixed_right] = _device(fixed_right, "1", "fixed-alarm")
        devices[fixed_shared] = _device(fixed_shared, "1", "fixed-alarm")

        if pattern == 0:  # full overlap of all non-fixed devices
            left_nonfixed = list(device_ids)
            right_nonfixed = list(device_ids)
            shared_nonfixed = list(device_ids)
            left = [*left_nonfixed, fixed_left, fixed_shared]
            right = [*right_nonfixed, fixed_right, fixed_shared]
            outcome = "tie"
        elif pattern == 1:  # no overlap among non-fixed devices
            split = rng.randint(1, n_nonfixed - 1)
            left_nonfixed = device_ids[:split]
            right_nonfixed = device_ids[split:]
            left = [*left_nonfixed, fixed_left]
            right = [*right_nonfixed, fixed_right]
            outcome = rng.choice(["left", "right", "tie"])
        else:  # mixed overlap
            shared_count = rng.randint(1, min(5, n_nonfixed - 2))
            left_only_count = rng.randint(1, n_nonfixed - shared_count - 1)
            right_only_count = n_nonfixed - shared_count - left_only_count
            shared_nonfixed = device_ids[:shared_count]
            left_only = device_ids[shared_count : shared_count + left_only_count]
            right_only = device_ids[shared_count + left_only_count :]
            left = [*left_only, *shared_nonfixed, fixed_left, fixed_shared]
            right = [*right_only, *shared_nonfixed, fixed_right, fixed_shared]
            outcome = rng.choice(["left", "right", "tie"])

        rng.shuffle(left)
        rng.shuffle(right)
        observations[window_id] = outcome

        is_incomplete = rng.random() < incomplete_rate
        if is_incomplete:
            # Arrival contract: one roster completion marker is false.
            incomplete_ids.append(window_id)
            receipts.append(
                {
                    "window_id": window_id,
                    "side": "left",
                    "complete": True,
                    "members": left,
                }
            )
            receipts.append(
                {
                    "window_id": window_id,
                    "side": "right",
                    "complete": False,
                    "members": right,
                }
            )
        else:
            complete_ids.append(window_id)
            receipts.append(
                {
                    "window_id": window_id,
                    "receipt_id": f"{window_id}-LEFT",
                    "side": "left",
                    "complete": True,
                    "members": left,
                }
            )
            receipts.append(
                {
                    "window_id": window_id,
                    "receipt_id": f"{window_id}-RIGHT",
                    "side": "right",
                    "complete": True,
                    "members": right,
                }
            )

    offsets = {category: round(rng.uniform(-0.6, 0.6), 6) for category in class_ids}
    offsets["fixed-alarm"] = 12.0  # Must be ignored for p=1 devices.
    return {
        "revision": f"{name}-rev",
        "class_offsets": offsets,
        "devices": devices,
        "receipts": receipts,
        "observations": observations,
        "_expected_complete": complete_ids,
        "_expected_incomplete": incomplete_ids,
    }


def run_timed(label: str, payload: dict[str, Any], strategy: str) -> tuple[Any, float]:
    started = time.perf_counter()
    result = evaluate_batch(payload, repartition=strategy)
    elapsed = time.perf_counter() - started
    print(
        f"[{label}] strategy={strategy} status={result.status} "
        f"complete={result.complete_count} incomplete={result.incomplete_count} "
        f"zero={result.zero_support_count} loss={result.loss:.12g} "
        f"elapsed={elapsed * 1000:.3f} ms"
    )
    if result.status != "valid":
        raise AssertionError(f"{label}/{strategy} unexpected status {result.status}")
    return result, elapsed


def check_equivalence(label: str, payload: dict[str, Any]) -> list[float]:
    window_payload = {
        key: value
        for key, value in payload.items()
        if key not in ("receipts", "observations", "_expected_complete", "_expected_incomplete")
    }
    # Convert side receipts back into paired window records for the centralized
    # same-input check.
    paired_windows = []
    by_window_map: dict[str, dict[str, Any]] = {}
    for receipt in payload["receipts"]:
        wid = receipt["window_id"]
        entry = by_window_map.setdefault(
            wid,
            {
                "window_id": wid,
                "observation": payload["observations"][wid],
                "left": {"complete": True, "members": []},
                "right": {"complete": True, "members": []},
            },
        )
        side = receipt["side"]
        entry[side]["complete"] = receipt["complete"]
        entry[side]["members"] = receipt["members"]
    paired_windows.extend(by_window_map.values())
    window_payload["windows"] = paired_windows

    centralized, central_dt = run_timed(f"{label}/central-window", window_payload, "direct")
    by_window, window_dt = run_timed(f"{label}/receipt-window-group", payload, "by_window")
    by_side, side_dt = run_timed(f"{label}/receipt-side-join", payload, "by_side")

    expected_complete = set(payload["_expected_complete"])
    expected_incomplete = set(payload["_expected_incomplete"])
    assert set(centralized.complete_window_ids) == expected_complete
    assert set(by_window.complete_window_ids) == expected_complete
    assert set(by_side.complete_window_ids) == expected_complete
    assert {item.window_id for item in centralized.incomplete_windows} == expected_incomplete
    assert {item.window_id for item in by_window.incomplete_windows} == expected_incomplete
    assert {item.window_id for item in by_side.incomplete_windows} == expected_incomplete

    assert math_isclose(by_window.loss, centralized.loss, 1e-12)
    assert math_isclose(by_side.loss, centralized.loss, 1e-12)
    for category in centralized.class_ids:
        assert math_isclose(
            by_window.gradients[category], centralized.gradients[category], 1e-12
        )
        assert math_isclose(
            by_side.gradients[category], centralized.gradients[category], 1e-12
        )
    return [central_dt, window_dt, side_dt]


def math_isclose(a: float, b: float, tol: float) -> bool:
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


def check_edge_contract() -> None:
    payload = {
        "revision": "edge-contract",
        "class_offsets": {"a": 0.0, "b": 0.0},
        "devices": {
            "shared": {"base_probability": "1/2", "class": "a"},
            "left_only": {"base_probability": "1/3", "class": "a"},
            "right_only": {"base_probability": "2/3", "class": "b"},
            "fixed_one": {"base_probability": 1, "class": "a"},
            "fixed_zero": {"base_probability": 0, "class": "b"},
        },
        "windows": [
            {"window_id": "full-overlap-tie", "observation": "tie", "left": ["shared"], "right": ["shared"]},
            {"window_id": "full-overlap-left-zero", "observation": "left", "left": ["shared"], "right": ["shared"]},
            {"window_id": "no-overlap-left", "observation": "left", "left": ["left_only"], "right": ["right_only"]},
            {"window_id": "fixed-endpoint", "observation": "tie", "left": ["fixed_one"], "right": ["fixed_one"]},
            {"window_id": "fixed-zero-only", "observation": "tie", "left": ["fixed_zero"], "right": ["fixed_zero"]},
            {
                "window_id": "incomplete-1",
                "observation": "left",
                "left": {"complete": True, "members": ["left_only"]},
                "right": {"complete": False, "members": ["right_only"]},
            },
        ],
    }
    result = evaluate_batch(payload, repartition="direct")
    assert result.status == "zero_support"
    assert result.zero_support_window_ids == ["full-overlap-left-zero"]
    assert result.incomplete_count == 1
    assert result.incomplete_windows[0].window_id == "incomplete-1"
    no_overlap = next(w for w in result.windows if w.window_id == "no-overlap-left")
    assert math_isclose(no_overlap.probabilities["left"], 1 / 9, 1e-14)

    empty = evaluate_receipts(
        [{"window_id": "only-left", "side": "left", "complete": True, "members": []}],
        devices={},
        observations={"only-left": "tie"},
    )
    assert empty.status == "no_valid_batch"
    assert empty.loss is None and empty.gradients is None
    print("[edge-contract] PASS: overlap, no-overlap, endpoints, incomplete, zero support, empty batch")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=1000)
    parser.add_argument("--max-nonfixed", type=int, default=20)
    parser.add_argument("--deadline-seconds", type=float, default=5.0)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    check_edge_contract()
    report: dict[str, Any] = {"windows_per_batch": args.windows, "max_nonfixed": args.max_nonfixed, "batches": {}}
    timings: dict[str, list[float]] = {}

    for label, class_count, seed in (
        ("representative-few-classes", 5, 101),
        ("representative-many-classes", 100, 202),
    ):
        payload = generate_receipt_batch(
            name=label,
            windows=args.windows,
            max_nonfixed=args.max_nonfixed,
            class_count=class_count,
            seed=seed,
        )
        timings[label] = check_equivalence(label, payload)
        report["batches"][label] = {
            "class_count": class_count,
            "device_count": len(payload["devices"]),
            "receipt_count": len(payload["receipts"]),
            "elapsed_seconds_by_path": {
                "central_window": timings[label][0],
                "receipt_window_group": timings[label][1],
                "receipt_side_join": timings[label][2],
            },
        }
        slowest = max(timings[label])
        if slowest > args.deadline_seconds:
            raise AssertionError(
                f"{label} exceeded {args.deadline_seconds:.3f}s: {slowest:.6f}s"
            )

    report["deadline_seconds"] = args.deadline_seconds
    report["passed"] = True
    print("\nACCEPTANCE REPORT")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
    print("ACCEPTANCE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
