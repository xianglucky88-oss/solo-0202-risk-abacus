"""Acceptance tests for paired roster calibration.

Run with the standard library only::

    python3 -m unittest -v tests.test_paired_calibration

or directly::

    python3 tests/test_paired_calibration.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from riskabacus.paired_calibration import (  # noqa: E402
    CanonicalWindow,
    DeviceSpec,
    PairedInputError,
    VersionCatalog,
    enumerate_window_reference,
    evaluate_batch,
    evaluate_receipts,
    evaluate_windows,
    score_window,
)


def close(expected: float, actual: float, tolerance: float = 1e-11) -> bool:
    if math.isinf(expected) or math.isinf(actual):
        return expected == actual
    return math.isclose(expected, actual, rel_tol=tolerance, abs_tol=tolerance)


class PairedCalibrationTests(unittest.TestCase):
    def test_no_overlap_known_log_likelihood_and_gradient(self) -> None:
        batch = {
            "revision": "unit-known",
            "class_offsets": {"a": 0.0, "b": 0.0},
            "devices": {
                "A": {"base_probability": "1/2", "class": "a"},
                "B": {"base_probability": "1/2", "class": "b"},
            },
            "windows": [
                {
                    "window_id": "W-no-overlap",
                    "observation": "left",
                    "left": ["A"],
                    "right": ["B"],
                }
            ],
        }
        result = evaluate_batch(batch)
        self.assertEqual(result.status, "valid")
        self.assertEqual(result.complete_window_ids, ["W-no-overlap"])
        self.assertAlmostEqual(result.loss, math.log(4.0), delta=1e-15)
        self.assertAlmostEqual(result.gradients["a"], -0.5, delta=1e-14)
        self.assertAlmostEqual(result.gradients["b"], 0.5, delta=1e-14)
        window = result.windows[0]
        self.assertAlmostEqual(window.probabilities["left"], 0.25, delta=1e-15)
        self.assertAlmostEqual(window.probabilities["tie"], 0.5, delta=1e-15)
        self.assertAlmostEqual(window.probabilities["right"], 0.25, delta=1e-15)

    def test_full_overlap_and_zero_support(self) -> None:
        catalog = VersionCatalog(
            revision="overlap",
            offsets={"c": 0.37},
            devices={"D": DeviceSpec("D", 0.5, "c", False)},
        )
        tie_window = CanonicalWindow("W-tie", "tie", ("D",), ("D",))
        tie = score_window(tie_window, catalog, ["c"])
        self.assertFalse(tie.zero_support)
        self.assertAlmostEqual(tie.probabilities["tie"], 1.0, delta=0.0)
        self.assertAlmostEqual(tie.nll, 0.0, delta=0.0)
        self.assertAlmostEqual(tie.gradient["c"], 0.0, delta=0.0)
        self.assertEqual(tie.shared_devices, ["D"])

        left_window = CanonicalWindow("W-left", "left", ("D",), ("D",))
        left = score_window(left_window, catalog, ["c"])
        self.assertTrue(left.zero_support)
        self.assertEqual(left.observed_probability, None)
        self.assertTrue(math.isinf(left.nll))
        self.assertIsNone(left.gradient)

        batch = evaluate_batch(
            {
                "class_offsets": {"c": 0.37},
                "devices": {"D": {"base_probability": 0.5, "class": "c"}},
                "windows": [
                    {"window_id": "W-tie", "observation": "tie", "left": ["D"], "right": ["D"]},
                    {"window_id": "W-left", "observation": "left", "left": ["D"], "right": ["D"]},
                ],
            }
        )
        self.assertEqual(batch.status, "zero_support")
        self.assertTrue(math.isinf(batch.loss))
        self.assertIsNone(batch.gradients)
        self.assertEqual(batch.zero_support_window_ids, ["W-left"])
        self.assertEqual(batch.complete_count, 2)

    def test_incomplete_and_no_valid_batch(self) -> None:
        base = {
            "class_offsets": {"c": 0.0},
            "devices": {"D": {"base_probability": 0.5, "class": "c"}},
        }
        incomplete_only = evaluate_batch(
            {
                **base,
                "receipts": [
                    {"window_id": "W1", "side": "left", "complete": True, "members": ["D"]},
                    {"window_id": "W1", "side": "right", "complete": False, "members": ["D"]},
                ],
                "observations": {"W1": "tie"},
            }
        )
        self.assertEqual(incomplete_only.status, "no_valid_batch")
        self.assertIsNone(incomplete_only.loss)
        self.assertIsNone(incomplete_only.gradients)
        self.assertEqual(incomplete_only.complete_window_ids, [])
        self.assertEqual(len(incomplete_only.incomplete_windows), 1)
        item = incomplete_only.incomplete_windows[0].to_dict()
        self.assertEqual(item["window_id"], "W1")
        self.assertTrue(item["left_complete"])
        self.assertFalse(item["right_complete"])
        self.assertIn("right_completion", item["missing"])

        mixed = evaluate_batch(
            {
                **base,
                "windows": [
                    {"window_id": "OK", "observation": "tie", "left": ["D"], "right": ["D"]},
                    {
                        "window_id": "BAD",
                        "observation": "tie",
                        "left": {"complete": True, "members": ["D"]},
                        "right": {"complete": False, "members": []},
                    },
                ],
            }
        )
        self.assertEqual(mixed.status, "valid")
        self.assertEqual(mixed.complete_window_ids, ["OK"])
        self.assertEqual([x.window_id for x in mixed.incomplete_windows], ["BAD"])
        self.assertAlmostEqual(mixed.loss, 0.0)
        self.assertEqual(mixed.gradients["c"], 0.0)

        missing_right = evaluate_receipts(
            [{"window_id": "MISSING-RIGHT", "side": "left", "complete": True, "members": ["D"]}],
            devices={"D": {"base_probability": 0.5, "class": "c"}},
            class_offsets={"c": 0.0},
            observations={"MISSING-RIGHT": "tie"},
        )
        self.assertEqual(missing_right.status, "no_valid_batch")
        self.assertEqual(missing_right.complete_window_ids, [])
        incomplete = missing_right.incomplete_windows[0].to_dict()
        self.assertEqual(incomplete["window_id"], "MISSING-RIGHT")
        self.assertTrue(incomplete["left_complete"])
        self.assertFalse(incomplete["right_complete"])
        self.assertIn("right_receipt", incomplete["missing"])

    def test_fixed_probability_endpoints(self) -> None:
        batch = evaluate_batch(
            {
                "class_offsets": {"fixed": 5.0, "random": 0.0},
                "devices": {
                    "L1": {"base_probability": 1, "class": "fixed"},
                    "R0": {"base_probability": 0, "class": "fixed"},
                    "R1": {"base_probability": 1, "class": "fixed"},
                    "R2": {"base_probability": "1/2", "class": "random"},
                },
                "windows": [
                    # L1 always alarms (+1); R0 never alarms; R2 is random (-1).
                    {"window_id": "supported", "observation": "left", "left": ["L1"], "right": ["R0", "R2"]},
                    # Same deterministic shift can never produce D < 0.
                    {"window_id": "random-impossible-right", "observation": "right", "left": ["L1"], "right": ["R0", "R2"]},
                    # L1 and R1 are both fixed-alarm devices: D is deterministically 0.
                    {"window_id": "tie-fixed", "observation": "tie", "left": ["L1"], "right": ["R1"]},
                    # L1 fixed alarm versus R0 fixed silence: D is deterministically +1.
                    {"window_id": "fixed-impossible-right", "observation": "right", "left": ["L1"], "right": ["R0"]},
                ],
            }
        )
        self.assertEqual(batch.status, "zero_support")
        self.assertCountEqual(
            batch.zero_support_window_ids,
            ["random-impossible-right", "fixed-impossible-right"],
        )
        supported = next(w for w in batch.windows if w.window_id == "supported")
        self.assertAlmostEqual(supported.probabilities["left"], 0.5, delta=1e-15)
        self.assertAlmostEqual(supported.probabilities["tie"], 0.5, delta=1e-15)
        self.assertAlmostEqual(supported.gradient["fixed"], 0.0, delta=1e-15)
        self.assertAlmostEqual(supported.gradient["random"], 0.5, delta=1e-14)
        tie_fixed = next(w for w in batch.windows if w.window_id == "tie-fixed")
        self.assertFalse(tie_fixed.zero_support)
        self.assertAlmostEqual(tie_fixed.probabilities["tie"], 1.0, delta=0.0)
        self.assertAlmostEqual(tie_fixed.nll, 0.0, delta=0.0)
        self.assertAlmostEqual(tie_fixed.gradient["fixed"], 0.0, delta=0.0)

    def test_two_repartition_strategies_match_centralized(self) -> None:
        rng = random.Random(20261212)
        device_ids = [f"D{i:02d}" for i in range(12)]
        classes = ["alpha", "beta", "gamma", "delta"]
        devices = {
            device_id: {
                "base_probability": rng.choice(["1/4", "1/3", "1/2", "3/5", "2/3", "4/5"]),
                "class": classes[i % len(classes)],
            }
            for i, device_id in enumerate(device_ids)
        }
        offsets = {category: rng.uniform(-0.8, 0.8) for category in classes}
        observations = ["left", "right", "tie"]

        windows = []
        receipts = []
        observation_map = {}
        pool = list(device_ids)
        for w in range(24):
            wid = f"W{w:03d}"
            left_only_ids = rng.sample(pool, rng.randint(1, 4))
            remaining = [d for d in pool if d not in left_only_ids]
            right_only_ids = rng.sample(remaining, rng.randint(1, 4))
            remaining = [d for d in remaining if d not in right_only_ids]
            shared_ids = rng.sample(remaining, rng.randint(0, 4))
            left = left_only_ids + shared_ids
            right = right_only_ids + shared_ids
            rng.shuffle(left)
            rng.shuffle(right)
            outcome = observations[rng.randrange(3)]
            observation_map[wid] = outcome
            windows.append(
                {
                    "window_id": wid,
                    "observation": outcome,
                    "left": {"complete": True, "members": left},
                    "right": {"complete": True, "members": right},
                }
            )
            receipts.append(
                {"window_id": wid, "side": "left", "complete": True, "members": left}
            )
            receipts.append(
                {"window_id": wid, "side": "right", "complete": True, "members": right}
            )

        centralized = evaluate_windows(windows, devices=devices, class_offsets=offsets)
        by_window = evaluate_receipts(
            receipts,
            devices=devices,
            class_offsets=offsets,
            observations=observation_map,
            strategy="by_window",
        )
        by_side = evaluate_receipts(
            receipts,
            devices=devices,
            class_offsets=offsets,
            observations=observation_map,
            strategy="by_side",
        )

        for result in (centralized, by_window, by_side):
            self.assertEqual(result.status, "valid")
            self.assertEqual(result.complete_window_ids, centralized.complete_window_ids)
            self.assertEqual(result.zero_support_window_ids, [])
            self.assertTrue(math.isfinite(result.loss))
            self.assertEqual(set(result.gradients), set(offsets))
        self.assertAlmostEqual(by_window.loss, centralized.loss, delta=1e-14)
        self.assertAlmostEqual(by_side.loss, centralized.loss, delta=1e-14)
        for category in offsets:
            self.assertAlmostEqual(
                by_window.gradients[category],
                centralized.gradients[category],
                delta=1e-13,
            )
            self.assertAlmostEqual(
                by_side.gradients[category],
                centralized.gradients[category],
                delta=1e-13,
            )
        for cw, rw, sw in zip(centralized.windows, by_window.windows, by_side.windows):
            self.assertEqual(cw.window_id, rw.window_id)
            self.assertEqual(cw.window_id, sw.window_id)
            self.assertDictEqual(cw.probabilities, rw.probabilities)
            self.assertDictEqual(cw.gradient, rw.gradient)
            self.assertDictEqual(cw.gradient, sw.gradient)

    def test_repartition_identity_contract_with_zero_and_incomplete(self) -> None:
        devices = {
            "S": {"base_probability": "1/2", "class": "c"},
            "L": {"base_probability": "1/2", "class": "c"},
            "R": {"base_probability": "1/2", "class": "c"},
        }
        offsets = {"c": 0.1}
        windows = [
            {"window_id": "W-zero", "observation": "left", "left": ["S"], "right": ["S"]},
            {"window_id": "W-tie", "observation": "tie", "left": ["S"], "right": ["S"]},
            {"window_id": "W-valid", "observation": "left", "left": ["L"], "right": ["R"]},
            {
                "window_id": "W-incomplete",
                "observation": "left",
                "left": {"complete": True, "members": ["L"]},
                "right": {"complete": False, "members": ["R"]},
            },
        ]
        observations = {
            "W-zero": "left",
            "W-tie": "tie",
            "W-valid": "left",
            "W-incomplete": "left",
        }
        receipts = []
        for wid, members_left, members_right, right_complete in [
            ("W-zero", ["S"], ["S"], True),
            ("W-tie", ["S"], ["S"], True),
            ("W-valid", ["L"], ["R"], True),
            ("W-incomplete", ["L"], ["R"], False),
        ]:
            receipts.append({"window_id": wid, "side": "left", "complete": True, "members": members_left})
            receipts.append(
                {
                    "window_id": wid,
                    "side": "right",
                    "complete": right_complete,
                    "members": members_right,
                }
            )

        central = evaluate_windows(windows, devices=devices, class_offsets=offsets)
        by_window = evaluate_receipts(
            receipts,
            devices=devices,
            class_offsets=offsets,
            observations=observations,
            strategy="by_window",
        )
        by_side = evaluate_receipts(
            receipts,
            devices=devices,
            class_offsets=offsets,
            observations=observations,
            strategy="by_side",
        )

        for result in (central, by_window, by_side):
            self.assertEqual(result.status, "zero_support")
            self.assertTrue(math.isinf(result.loss))
            self.assertIsNone(result.gradients)
            self.assertCountEqual(
                result.complete_window_ids, ["W-zero", "W-tie", "W-valid"]
            )
            self.assertEqual(result.zero_support_window_ids, ["W-zero"])
            self.assertEqual([x.window_id for x in result.incomplete_windows], ["W-incomplete"])
        for source in (by_window, by_side):
            self.assertEqual(
                {w.window_id: w.probabilities for w in source.windows},
                {w.window_id: w.probabilities for w in central.windows},
            )

    def test_random_windows_match_exhaustive_reference_and_fd(self) -> None:
        rng = random.Random(987654)
        categories = ["c0", "c1", "c2", "c3"]
        catalog = VersionCatalog(
            offsets={c: rng.uniform(-1.2, 1.2) for c in categories},
            devices={},
        )
        windows = []
        for case in range(40):
            ids = [f"R{case:02d}-E{i}" for i in range(rng.randint(1, 8))]
            for i, device_id in enumerate(ids):
                base = rng.choice([0, 1, rng.choice([1 / 10, 1 / 4, 1 / 2, 3 / 4, 9 / 10])])
                catalog.add_device(device_id, {"base_probability": base, "class": categories[i % 4]})
            left = rng.sample(ids, rng.randint(0, len(ids)))
            right = rng.sample(ids, rng.randint(0, len(ids)))
            # Occasionally make exact full overlap; only tie is then supported.
            if case % 7 == 0:
                right = list(left)
                outcome = "tie"
            else:
                outcome = rng.choice(["left", "right", "tie"])
            window = CanonicalWindow(f"R{case:02d}", outcome, tuple(left), tuple(right))
            windows.append(window)

            production = score_window(window, catalog, categories)
            reference = enumerate_window_reference(window, catalog)
            for outcome_name in ("left", "right", "tie"):
                self.assertLess(
                    abs(production.probabilities[outcome_name] - reference["probabilities"][outcome_name]),
                    1e-12,
                    msg=(case, outcome_name),
                )
            if production.zero_support:
                self.assertEqual(reference["observed_probability"], 0.0)
                self.assertTrue(math.isinf(reference["nll"]))
                self.assertIsNone(reference["gradient"])
                continue

            self.assertLess(
                abs(production.observed_probability - reference["observed_probability"]),
                1e-12,
            )
            self.assertLess(abs(production.nll - reference["nll"]), 1e-12)
            for category in categories:
                expected = reference["gradient"][category]
                actual = production.gradient[category]
                scale = max(1.0, abs(expected))
                self.assertLess(abs(actual - expected), 1e-11 * scale, msg=(case, category))

            # Central finite-difference check on one class per several cases.
            if case % 5 == 0:
                category = categories[case % 4]
                original = catalog.offsets[category]
                eps = 1e-6

                def nll_at(delta: float) -> float:
                    catalog.offsets[category] = original + delta
                    try:
                        return score_window(window, catalog, categories).nll
                    finally:
                        catalog.offsets[category] = original

                fd = (nll_at(eps) - nll_at(-eps)) / (2 * eps)
                self.assertLess(
                    abs(production.gradient[category] - fd),
                    max(1e-7, 1e-7 * abs(fd)),
                    msg=(case, category, production.gradient[category], fd),
                )

    def test_unknown_device_is_rejected(self) -> None:
        with self.assertRaises(PairedInputError):
            evaluate_batch(
                {
                    "class_offsets": {"c": 0.0},
                    "devices": {"KNOWN": {"base_probability": 0.5, "class": "c"}},
                    "windows": [
                        {"window_id": "W", "observation": "tie", "left": ["UNKNOWN"], "right": []}
                    ],
                }
            )

    def test_json_cli_roundtrip(self) -> None:
        payload = {
            "class_offsets": {"a": 0.2},
            "devices": {"A": {"base_probability": "1/3", "class": "a"}},
            "windows": [{"window_id": "CLI", "observation": "tie", "left": ["A"], "right": []}],
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "batch.json")
            output_path = os.path.join(directory, "result.json")
            with open(input_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            from riskabacus.paired_calibration import main

            code = main(["--input", input_path, "--output", output_path])
            self.assertEqual(code, 0)
            with open(output_path, "r", encoding="utf-8") as handle:
                result = json.load(handle)
            self.assertEqual(result["status"], "valid")
            self.assertIn("loss", result)
            self.assertIn("gradient", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
