"""Paired on-duty roster calibration.

A window has a left roster and a right roster.  Every non-fixed device has an
independent Bernoulli alarm indicator for the shift.  A device appearing in
both rosters is the *same* alarm on both sides; it therefore contributes one
success to each side's count and cancels from the left-minus-right difference.

The field observation is only one of three coarse categories:

* ``left``  -- more left alarms than right alarms (``D > 0``);
* ``right`` -- more right alarms than left alarms (``D < 0``);
* ``tie``   -- equal alarm counts (``D == 0``).

For device ``i`` in class ``c`` the calibrated probability is

.. math::
    q_i = \operatorname{logit}^{-1}(\operatorname{logit}(p_i) + \theta_c)

except that baseline probabilities ``0`` and ``1`` remain fixed.

The production core uses a signed difference DP and an adjoint reverse pass to
obtain all class gradients in linear device count per DP state.  The module also
contains a small exhaustive reference used by the local acceptance script.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

__all__ = [
    "PairedInputError",
    "NoValidBatch",
    "ZeroSupportBatch",
    "DeviceSpec",
    "VersionCatalog",
    "CanonicalWindow",
    "IncompleteWindow",
    "WindowResult",
    "PairedBatchResult",
    "Fragment",
    "normalize_outcome",
    "normalize_side",
    "sigmoid_from_logit",
    "build_catalog",
    "parse_receipts",
    "assemble_windows",
    "score_window",
    "evaluate_batch",
    "evaluate_windows",
    "evaluate_receipts",
    "calibrate_paired_batch",
    "enumerate_window_reference",
    "main",
]


OUTCOME_LEFT = "left"
OUTCOME_RIGHT = "right"
OUTCOME_TIE = "tie"

OUTCOME_ALIASES: dict[str, str] = {
    "left": OUTCOME_LEFT,
    "l": OUTCOME_LEFT,
    "left_more": OUTCOME_LEFT,
    "left-more": OUTCOME_LEFT,
    "left_alarm_more": OUTCOME_LEFT,
    "left-alarm-more": OUTCOME_LEFT,
    "left_gt_right": OUTCOME_LEFT,
    "left>right": OUTCOME_LEFT,
    "leftgreaterthanright": OUTCOME_LEFT,
    "more_left": OUTCOME_LEFT,
    "left_count_more": OUTCOME_LEFT,
    "左侧告警更多": OUTCOME_LEFT,
    "左侧更多": OUTCOME_LEFT,
    "左边更多": OUTCOME_LEFT,
    "左多": OUTCOME_LEFT,
    "左侧": OUTCOME_LEFT,
    "左": OUTCOME_LEFT,
    "1": OUTCOME_LEFT,
    "1.0": OUTCOME_LEFT,
    "right": OUTCOME_RIGHT,
    "r": OUTCOME_RIGHT,
    "right_more": OUTCOME_RIGHT,
    "right-more": OUTCOME_RIGHT,
    "right_alarm_more": OUTCOME_RIGHT,
    "right-alarm-more": OUTCOME_RIGHT,
    "right_gt_left": OUTCOME_RIGHT,
    "right>left": OUTCOME_RIGHT,
    "rightgreaterthanleft": OUTCOME_RIGHT,
    "more_right": OUTCOME_RIGHT,
    "right_count_more": OUTCOME_RIGHT,
    "右侧告警更多": OUTCOME_RIGHT,
    "右侧更多": OUTCOME_RIGHT,
    "右边更多": OUTCOME_RIGHT,
    "右多": OUTCOME_RIGHT,
    "右侧": OUTCOME_RIGHT,
    "右": OUTCOME_RIGHT,
    "-1": OUTCOME_RIGHT,
    "-1.0": OUTCOME_RIGHT,
    "tie": OUTCOME_TIE,
    "t": OUTCOME_TIE,
    "draw": OUTCOME_TIE,
    "equal": OUTCOME_TIE,
    "even": OUTCOME_TIE,
    "tied": OUTCOME_TIE,
    "same": OUTCOME_TIE,
    "tie_count": OUTCOME_TIE,
    "平手": OUTCOME_TIE,
    "平局": OUTCOME_TIE,
    "持平": OUTCOME_TIE,
    "一样多": OUTCOME_TIE,
    "相同": OUTCOME_TIE,
    "平": OUTCOME_TIE,
    "0": OUTCOME_TIE,
    "0.0": OUTCOME_TIE,
    "=": OUTCOME_TIE,
}

SIDE_ALIASES: dict[str, str] = {
    "left": "left",
    "l": "left",
    "left_side": "left",
    "left_roster": "left",
    "左侧": "left",
    "左边": "left",
    "左": "left",
    "right": "right",
    "r": "right",
    "right_side": "right",
    "right_roster": "right",
    "右侧": "right",
    "右边": "right",
    "右": "right",
}

OFFSET_KEYS = (
    "class_offsets",
    "class_log_odds_offsets",
    "log_odds_offsets",
    "log_odds_shift_by_class",
    "offsets",
    "offset_by_class",
    "theta_by_class",
    "thetas",
    "theta",
    "class_offset",
)
DEVICE_KEYS = (
    "devices",
    "device_catalog",
    "device_probabilities",
    "device_base_probabilities",
    "base_probabilities",
    "base_probability_by_device",
    "device_parameters",
)
WINDOW_KEYS = ("windows", "window_records", "paired_windows", "window_batch")
RECEIPT_KEYS = (
    "receipts",
    "roster_receipts",
    "input_receipts",
    "receipt_records",
)
OBSERVATION_KEYS = (
    "observation",
    "outcome",
    "report",
    "field_report",
    "verdict",
    "result",
    "reading",
)


class PairedInputError(ValueError):
    """The paired roster batch is malformed."""


class NoValidBatch(PairedInputError):
    """Raised by the strict helper when no window is complete."""


class ZeroSupportBatch(PairedInputError):
    """Raised by the strict helper when a complete observation has zero support."""


def _first(mapping: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "y", "1", "complete", "completed", "ready", "ok"):
            return True
        if text in ("false", "no", "n", "0", "incomplete", "not_complete", "pending"):
            return False
    raise PairedInputError(f"cannot interpret completion flag: {value!r}")


def normalize_outcome(value: Any) -> str:
    """Normalize the three field reports to ``left``, ``right`` or ``tie``."""
    if isinstance(value, bool):
        raise PairedInputError("boolean is not a valid alarm comparison outcome")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise PairedInputError(f"invalid outcome: {value!r}")
        number = int(value)
        if float(value) != number or number not in (-1, 0, 1):
            raise PairedInputError(f"numeric outcome must be -1, 0 or 1: {value!r}")
        return {1: OUTCOME_LEFT, 0: OUTCOME_TIE, -1: OUTCOME_RIGHT}[number]
    if isinstance(value, str):
        key = value.strip().lower()
        compact = re.sub(r"[\s_\-:：]+", "", key)
        for candidate in (key, compact, value.strip()):
            if candidate in OUTCOME_ALIASES:
                return OUTCOME_ALIASES[candidate]
        # Common Chinese punctuation-free forms were handled by compacting.
        raise PairedInputError(f"unknown alarm comparison outcome: {value!r}")
    raise PairedInputError(f"unsupported outcome type: {type(value).__name__}")


def normalize_side(value: Any) -> str:
    if not isinstance(value, str):
        raise PairedInputError(f"invalid roster side: {value!r}")
    key = value.strip().lower()
    compact = re.sub(r"[\s_\-]+", "", key)
    if key in SIDE_ALIASES:
        return SIDE_ALIASES[key]
    if compact in SIDE_ALIASES:
        return SIDE_ALIASES[compact]
    if value.strip() in SIDE_ALIASES:
        return SIDE_ALIASES[value.strip()]
    raise PairedInputError(f"unknown roster side: {value!r}")


def parse_probability(value: Any) -> tuple[float, bool]:
    """Return ``(float probability, is_endpoint_0_or_1)``."""
    if isinstance(value, bool):
        raise PairedInputError("probability must not be a boolean")
    if isinstance(value, Fraction):
        exact = value
    elif isinstance(value, int):
        exact = Fraction(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise PairedInputError("probability must be finite")
        exact = Fraction(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            exact = Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise PairedInputError(f"invalid probability {value!r}") from exc
    else:
        raise PairedInputError(f"unsupported probability input {value!r}")
    if not 0 <= exact <= 1:
        raise PairedInputError(f"probability outside [0, 1]: {value!r}")
    endpoint = exact == 0 or exact == 1
    return float(exact), endpoint


def parse_offset(value: Any) -> float:
    if isinstance(value, bool):
        raise PairedInputError("offset must be numeric")
    if isinstance(value, Fraction):
        result = float(value)
    elif isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(Fraction(value.strip()))
        except (ValueError, ZeroDivisionError) as exc:
            raise PairedInputError(f"invalid log-odds offset {value!r}") from exc
    else:
        raise PairedInputError(f"unsupported offset input {value!r}")
    if not math.isfinite(result):
        raise PairedInputError("log-odds offset must be finite")
    return result


def sigmoid_from_logit(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def adjusted_probability(base: float, endpoint: bool, offset: float) -> float:
    if endpoint or base == 0.0 or base == 1.0:
        return base
    # log(p/(1-p)) computed without subtracting two nearby floats for p near 0/1.
    logit = math.log(base) - math.log1p(-base)
    return sigmoid_from_logit(logit + offset)


@dataclass(frozen=True)
class DeviceSpec:
    device_id: str
    base_probability: float
    category: str = "default"
    fixed_endpoint: bool = False


@dataclass
class VersionCatalog:
    """Device baseline probabilities and class log-odds offsets."""

    revision: str | None = None
    offsets: dict[str, float] = field(default_factory=dict)
    devices: dict[str, DeviceSpec] = field(default_factory=dict)

    def add_offset(self, category: Any, value: Any) -> None:
        category_name = str(category)
        self.offsets[category_name] = parse_offset(value)

    def add_device(
        self,
        device_id: Any,
        value: Any,
        category: Any = None,
    ) -> DeviceSpec:
        device_id_text = str(device_id)
        if isinstance(value, DeviceSpec):
            spec = value
            if spec.device_id != device_id_text:
                spec = DeviceSpec(device_id_text, spec.base_probability, spec.category, spec.fixed_endpoint)
        elif isinstance(value, Mapping):
            probability_value = _first(
                value,
                (
                    "base_probability",
                    "baseline_probability",
                    "alarm_probability",
                    "base",
                    "probability",
                    "p",
                ),
            )
            if probability_value is None:
                raise PairedInputError(f"device {device_id_text!r} has no baseline probability")
            base, endpoint = parse_probability(probability_value)
            category_value = category
            if category_value is None:
                category_value = _first(
                    value,
                    ("category", "device_category", "class", "device_class", "type", "device_type", "group"),
                    "default",
                )
            spec = DeviceSpec(device_id_text, base, str(category_value), endpoint)
        else:
            base, endpoint = parse_probability(value)
            spec = DeviceSpec(device_id_text, base, str(category or "default"), endpoint)

        existing = self.devices.get(device_id_text)
        if existing is not None:
            if (
                existing.base_probability != spec.base_probability
                or existing.fixed_endpoint != spec.fixed_endpoint
                or existing.category != spec.category
            ):
                raise PairedInputError(
                    f"conflicting metadata for device {device_id_text!r}: "
                    f"{existing!r} versus {spec!r}"
                )
        self.devices[device_id_text] = spec
        if spec.category not in self.offsets:
            self.offsets[spec.category] = 0.0
        return spec

    def category_ids(self) -> list[str]:
        """Return classes in version/offset insertion order, plus device classes."""
        result: list[str] = []
        seen: set[str] = set()
        for category in self.offsets:
            if category not in seen:
                seen.add(category)
                result.append(category)
        for spec in self.devices.values():
            if spec.category not in seen:
                seen.add(spec.category)
                result.append(spec.category)
        return result

    def offset_for(self, category: str) -> float:
        return self.offsets.get(category, 0.0)

    def require(self, device_id: str) -> DeviceSpec:
        try:
            return self.devices[device_id]
        except KeyError as exc:
            raise PairedInputError(
                f"device {device_id!r} is listed in a roster but absent from the version catalog"
            ) from exc


def _extract_offset_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    for key in OFFSET_KEYS:
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for category, item in value.items():
                if isinstance(item, Mapping):
                    offset = _first(
                        item,
                        ("log_odds_offset", "offset", "theta", "shift", "log_odds_shift"),
                    )
                    if offset is None:
                        raise PairedInputError(f"offset for class {category!r} is missing")
                    result[str(category)] = offset
                else:
                    result[str(category)] = item
            return result
        if isinstance(value, list):
            if all(isinstance(item, Mapping) for item in value):
                result = {}
                for item in value:
                    category = _first(item, ("class", "category", "device_class", "class_id", "category_id"))
                    offset = _first(
                        item,
                        ("log_odds_offset", "offset", "theta", "shift", "log_odds_shift"),
                    )
                    if category is None or offset is None:
                        raise PairedInputError("each class offset needs class and offset")
                    result[str(category)] = offset
                return result
            numeric_items = [
                item
                for item in value
                if isinstance(item, (int, float, Fraction, str)) and not isinstance(item, bool)
            ]
            if len(numeric_items) == len(value):
                names = _first(
                    data,
                    ("class_names", "class_ids", "categories", "category_names", "classes"),
                )
                if isinstance(names, list) and len(names) == len(value):
                    return {str(name): offset for name, offset in zip(names, value)}
                raise PairedInputError(
                    "numeric offset vector requires a parallel class_names/class_ids list"
                )
            raise PairedInputError("class offsets list must contain mappings or numeric values")
    # A "classes" mapping may directly contain numeric shared offsets.
    classes = data.get("classes")
    if isinstance(classes, Mapping) and all(not isinstance(v, (Mapping, list)) for v in classes.values()):
        return {str(k): v for k, v in classes.items()}
    return {}


def build_catalog(payload: Mapping[str, Any] | VersionCatalog | None) -> VersionCatalog:
    if isinstance(payload, VersionCatalog):
        return payload
    if payload is None:
        return VersionCatalog()
    if not isinstance(payload, Mapping):
        raise PairedInputError("batch payload must be a mapping")

    nested_version = payload.get("version")
    version_data = nested_version if isinstance(nested_version, Mapping) else {}
    merged: dict[str, Any] = {**version_data, **dict(payload)}
    revision = merged.get("revision") or version_data.get("id") or payload.get("version_id")
    if revision is None and isinstance(nested_version, str):
        revision = nested_version

    catalog = VersionCatalog(revision=str(revision) if revision is not None else None)
    for category, value in _extract_offset_mapping(merged).items():
        catalog.add_offset(category, value)

    device_data = _first(merged, DEVICE_KEYS)
    if isinstance(device_data, Mapping):
        for device_id, value in device_data.items():
            catalog.add_device(device_id, value)
    elif isinstance(device_data, list):
        for item in device_data:
            if not isinstance(item, Mapping):
                raise PairedInputError("device catalog list entries must be mappings")
            device_id = _first(item, ("device_id", "id", "code", "device_code", "name"))
            if device_id is None:
                raise PairedInputError("device catalog entry lacks an id")
            catalog.add_device(str(device_id), item)

    class_map = _first(
        merged,
        ("device_classes", "class_by_device", "categories_by_device", "device_category_by_id"),
    )
    if isinstance(class_map, Mapping):
        for device_id, category in class_map.items():
            if device_id in catalog.devices:
                existing = catalog.devices[str(device_id)]
                catalog.devices[str(device_id)] = DeviceSpec(
                    existing.device_id,
                    existing.base_probability,
                    str(category),
                    existing.fixed_endpoint,
                )
            else:
                catalog.add_device(str(device_id), {"base_probability": 0.5}, category)
    return catalog


@dataclass(frozen=True)
class Fragment:
    """One parsed roster side or one paired receipt's side fragment."""

    window_id: str
    side: str | None
    complete: bool
    members: tuple[str, ...]
    observation: str | None = None


@dataclass(frozen=True)
class CanonicalWindow:
    window_id: str
    outcome: str
    left_members: tuple[str, ...]
    right_members: tuple[str, ...]
    left_complete: bool = True
    right_complete: bool = True


@dataclass(frozen=True)
class IncompleteWindow:
    window_id: str
    left_complete: bool
    right_complete: bool
    missing: tuple[str, ...]
    left_member_count: int
    right_member_count: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "left_complete": self.left_complete,
            "right_complete": self.right_complete,
            "missing": list(self.missing),
            "left_member_count": self.left_member_count,
            "right_member_count": self.right_member_count,
            "reason": self.reason,
        }


@dataclass
class ParsedBatch:
    windows: list[CanonicalWindow]
    incomplete: list[IncompleteWindow]
    strategy: str


def _member_id_from_mapping(item: Mapping[str, Any]) -> str:
    device_id = _first(item, ("device_id", "id", "code", "device_code", "name", "device"))
    if device_id is None:
        raise PairedInputError(f"roster member mapping has no device code: {item!r}")
    return str(device_id)


def _parse_member_value(value: Any, catalog: VersionCatalog) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if "," in text or re.search(r"\s", text):
            items = [part.strip() for part in re.split(r"[,\s]+", text) if part.strip()]
        else:
            items = [text]
        result = []
        for item in items:
            # Bare codes must be resolved from the version catalog; do not
            # invent a baseline probability for an unknown device.
            result.append(item)
        return result
    if isinstance(value, Mapping):
        # A roster wrapper normally has already been unwrapped.  A mapping here
        # may instead be ``{device_code: device_parameter_mapping}``.
        result = []
        for device_id, spec in value.items():
            if isinstance(spec, Mapping) and any(
                key in spec
                for key in ("base_probability", "baseline_probability", "probability", "p")
            ):
                catalog.add_device(str(device_id), spec)
            elif isinstance(spec, Mapping) and any(
                key in spec for key in ("device_id", "id", "code")
            ):
                member_id = _member_id_from_mapping(spec)
                catalog.add_device(member_id, spec)
                result.append(member_id)
                continue
            else:
                catalog.add_device(str(device_id), spec)
            result.append(str(device_id))
        return result
    if isinstance(value, Iterable):
        result = []
        for item in value:
            if isinstance(item, Mapping):
                device_id = _member_id_from_mapping(item)
                catalog.add_device(device_id, item)
                result.append(device_id)
            elif isinstance(item, (str, int)) and not isinstance(item, bool):
                device_id = str(item)
                if device_id not in catalog.devices:
                    # Embedded roster code without version parameters cannot be
                    # scored; leave resolution to produce the clear error.
                    pass
                result.append(device_id)
            else:
                raise PairedInputError(f"unsupported roster member: {item!r}")
        return result
    raise PairedInputError(f"unsupported roster member list: {value!r}")


def _observation_from_record(
    record: Mapping[str, Any],
    observations: Mapping[str, str] | None,
    window_id: str,
) -> str | None:
    for key in OBSERVATION_KEYS:
        value = record.get(key)
        if value is not None:
            if isinstance(value, Mapping):
                value = _first(value, ("outcome", "observation", "result", "label"))
            if value is not None:
                return normalize_outcome(value)
    if observations and window_id in observations:
        return normalize_outcome(observations[window_id])
    return None


def _parse_side_fragment(
    record: Mapping[str, Any],
    side: str,
    catalog: VersionCatalog,
    observation: str | None,
    window_id: str,
) -> Fragment | None:
    member_keys = (
        f"{side}_roster",
        f"{side}_list",
        f"{side}_members",
        f"{side}_devices",
        f"{side}_device_ids",
        f"{side}_codes",
        side,
    )
    completion_keys = (
        f"{side}_complete",
        f"{side}_completed",
        f"{side}_ready",
        f"{side}_is_complete",
        f"{side}_completion",
        f"{side}_receipt_complete",
    )

    member_value: Any = None
    for key in member_keys:
        if key in record and record[key] is not None:
            member_value = record[key]
            break

    completion_value: Any = None
    for key in completion_keys:
        if key in record and record[key] is not None:
            completion_value = record[key]
            break

    if isinstance(member_value, Mapping):
        nested_complete = _first(
            member_value,
            ("complete", "is_complete", "completed", "ready", "receipt_complete"),
        )
        if nested_complete is not None:
            completion_value = nested_complete
        nested_members = _first(
            member_value,
            ("members", "devices", "device_ids", "codes", "roster", "list", "member_ids"),
        )
        if nested_members is not None:
            member_value = nested_members

    if member_value is None and completion_value is None:
        return None

    complete = True if completion_value is None else _as_bool(completion_value)
    members = tuple(_parse_member_value(member_value, catalog)) if member_value is not None else ()
    return Fragment(window_id, side, complete, members, observation)


def parse_record(
    record: Any,
    catalog: VersionCatalog,
    observations: Mapping[str, str] | None = None,
) -> list[Fragment]:
    if not isinstance(record, Mapping):
        raise PairedInputError("each window/receipt record must be a mapping")
    window_id = _first(
        record,
        ("window_id", "window", "id", "window_identity", "shift_id", "shift"),
    )
    if window_id is None:
        raise PairedInputError("window/receipt record lacks window_id")
    window_id_text = str(window_id)
    observation = _observation_from_record(record, observations, window_id_text)

    explicit_side = _first(record, ("side", "roster_side", "endpoint", "list_side", "roster_endpoint"))
    if explicit_side is not None:
        side = normalize_side(explicit_side)
        member_value = _first(
            record,
            ("members", "devices", "device_ids", "codes", "roster", "list", "member_ids"),
        )
        complete_value = _first(
            record,
            ("complete", "is_complete", "completed", "ready", "receipt_complete"),
            True,
        )
        members = tuple(_parse_member_value(member_value, catalog)) if member_value is not None else ()
        return [Fragment(window_id_text, side, _as_bool(complete_value), members, observation)]

    fragments: list[Fragment] = []
    for side in ("left", "right"):
        fragment = _parse_side_fragment(record, side, catalog, observation, window_id_text)
        if fragment is not None:
            fragments.append(fragment)
    if not fragments:
        raise PairedInputError(f"window {window_id_text!r} has no left or right roster receipt")
    return fragments


def _record_iterable(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "window_id" in value or "receipt_id" in value:
            return [value]
        return list(value.values())
    return list(value)


def parse_receipts(
    receipts: Iterable[Any] | Mapping[str, Any],
    catalog: VersionCatalog | Mapping[str, Any] | None = None,
    observations: Mapping[str, str] | None = None,
) -> tuple[VersionCatalog, list[Fragment]]:
    """Parse side receipts or paired window receipts into fragments."""
    if catalog is None or isinstance(catalog, Mapping):
        catalog_obj = build_catalog(catalog or {})
    elif isinstance(catalog, VersionCatalog):
        catalog_obj = catalog
    else:
        raise PairedInputError("catalog must be a VersionCatalog or mapping")
    fragments: list[Fragment] = []
    for record in _record_iterable(receipts):
        fragments.extend(parse_record(record, catalog_obj, observations))
    return catalog_obj, fragments


def _normalize_strategy(strategy: str) -> str:
    text = str(strategy).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "auto": "auto",
        "direct": "direct",
        "centralized": "direct",
        "window": "by_window",
        "by_window": "by_window",
        "window_group": "by_window",
        "group_by_window": "by_window",
        "window_first": "by_window",
        "repartition_window": "by_window",
        "side": "by_side",
        "by_side": "by_side",
        "side_join": "by_side",
        "side_index": "by_side",
        "index_by_side": "by_side",
        "roster": "by_side",
        "repartition_side": "by_side",
        "repartition_a": "by_window",
        "repartition_b": "by_side",
        "method_a": "by_window",
        "method_b": "by_side",
    }
    if text not in aliases:
        raise PairedInputError(f"unknown repartition strategy: {strategy!r}")
    return aliases[text]


def _merge_side(fragments: list[Fragment]) -> tuple[bool, tuple[str, ...], str | None]:
    # An absent roster receipt is not a complete empty roster.
    complete = bool(fragments) and all(fragment.complete for fragment in fragments)
    members: list[str] = []
    observation: str | None = None
    for fragment in fragments:
        members.extend(fragment.members)
        if fragment.observation is not None:
            if observation is not None and observation != fragment.observation:
                raise PairedInputError("conflicting observations for the same window")
            observation = fragment.observation
    return complete, tuple(members), observation


def assemble_windows(
    fragments: Iterable[Fragment],
    strategy: str = "by_window",
) -> ParsedBatch:
    """Join left/right fragments using ``window_id`` plus device code.

    ``by_window`` groups all receipts in one window-centric pass.
    ``by_side`` builds separate left and right indexes and joins their key sets.
    Both return the same canonical identities.
    """
    strategy_name = _normalize_strategy(strategy)
    fragment_list = list(fragments)
    groups: dict[str, dict[str, list[Fragment]]] = {}

    if strategy_name == "by_side":
        left_index: dict[str, list[Fragment]] = {}
        right_index: dict[str, list[Fragment]] = {}
        for fragment in fragment_list:
            if fragment.side == "left":
                left_index.setdefault(fragment.window_id, []).append(fragment)
            elif fragment.side == "right":
                right_index.setdefault(fragment.window_id, []).append(fragment)
            else:
                raise PairedInputError("assembled fragments must identify a side")
        window_ids = sorted(set(left_index) | set(right_index))
        for window_id in window_ids:
            groups[window_id] = {
                "left": left_index.get(window_id, []),
                "right": right_index.get(window_id, []),
            }
    else:
        order: list[str] = []
        for fragment in fragment_list:
            if fragment.window_id not in groups:
                groups[fragment.window_id] = {"left": [], "right": []}
                order.append(fragment.window_id)
            if fragment.side is None:
                # Paired records were expanded into two side fragments already;
                # accepting a side-less fragment here keeps the API forgiving.
                for side in ("left", "right"):
                    groups[fragment.window_id][side].append(
                        Fragment(
                            fragment.window_id,
                            side,
                            fragment.complete,
                            fragment.members,
                            fragment.observation,
                        )
                    )
            elif fragment.side in ("left", "right"):
                groups[fragment.window_id][fragment.side].append(fragment)
            else:
                raise PairedInputError(f"unknown fragment side: {fragment.side!r}")
        window_ids = sorted(order)

    complete_windows: list[CanonicalWindow] = []
    incomplete: list[IncompleteWindow] = []

    for window_id in sorted(groups):
        left_fragments = groups[window_id].get("left", [])
        right_fragments = groups[window_id].get("right", [])
        left_complete, left_members, left_observation = _merge_side(left_fragments)
        right_complete, right_members, right_observation = _merge_side(right_fragments)
        observation = left_observation or right_observation
        if left_observation and right_observation and left_observation != right_observation:
            raise PairedInputError(f"conflicting observations for window {window_id!r}")

        missing: list[str] = []
        reasons: list[str] = []
        if not left_fragments:
            missing.append("left_receipt")
            reasons.append("left roster receipt missing")
        elif not left_complete:
            missing.append("left_completion")
            reasons.append("left roster completion flag is false")
        if not right_fragments:
            missing.append("right_receipt")
            reasons.append("right roster receipt missing")
        elif not right_complete:
            missing.append("right_completion")
            reasons.append("right roster completion flag is false")

        if not left_complete or not right_complete:
            incomplete.append(
                IncompleteWindow(
                    window_id=window_id,
                    left_complete=left_complete if left_fragments else False,
                    right_complete=right_complete if right_fragments else False,
                    missing=tuple(missing),
                    left_member_count=len(left_members),
                    right_member_count=len(right_members),
                    reason="; ".join(reasons) or "roster not complete",
                )
            )
            continue

        if len(set(left_members)) != len(left_members):
            raise PairedInputError(f"duplicate device code in left roster of window {window_id!r}")
        if len(set(right_members)) != len(right_members):
            raise PairedInputError(f"duplicate device code in right roster of window {window_id!r}")
        if observation is None:
            raise PairedInputError(f"complete window {window_id!r} has no field outcome")
        if observation not in (OUTCOME_LEFT, OUTCOME_RIGHT, OUTCOME_TIE):
            observation = normalize_outcome(observation)

        complete_windows.append(
            CanonicalWindow(
                window_id=window_id,
                outcome=observation,
                left_members=left_members,
                right_members=right_members,
                left_complete=True,
                right_complete=True,
            )
        )

    return ParsedBatch(windows=complete_windows, incomplete=incomplete, strategy=strategy_name)


@dataclass
class WindowResult:
    window_id: str
    observation: str
    probabilities: dict[str, float]
    observed_probability: float | None
    nll: float | None
    gradient: dict[str, float] | None
    shared_devices: list[str]
    left_only_devices: list[str]
    right_only_devices: list[str]
    zero_support: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "observation": self.observation,
            "probabilities": self.probabilities,
            "observed_probability": self.observed_probability,
            "negative_log_likelihood": self.nll,
            "gradient": self.gradient,
            "shared_devices": self.shared_devices,
            "left_only_devices": self.left_only_devices,
            "right_only_devices": self.right_only_devices,
            "zero_support": self.zero_support,
        }


@dataclass
class PairedBatchResult:
    status: str
    loss: float | None
    gradients: dict[str, float] | None
    class_ids: list[str]
    complete_window_ids: list[str]
    incomplete_windows: list[IncompleteWindow]
    zero_support_window_ids: list[str]
    windows: list[WindowResult]
    repartition: str
    revision: str | None = None
    complete_count: int = 0
    incomplete_count: int = 0
    zero_support_count: int = 0
    elapsed_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "revision": self.revision,
            "repartition": self.repartition,
            "loss": self.loss,
            "average_negative_log_likelihood": self.loss,
            "mean_nll": self.loss,
            "gradient": self.gradients,
            "gradients": self.gradients,
            "gradient_vector": self.gradient_vector,
            "class_ids": self.class_ids,
            "complete_window_ids": self.complete_window_ids,
            "incomplete_windows": [item.to_dict() for item in self.incomplete_windows],
            "zero_support_window_ids": self.zero_support_window_ids,
            "complete_count": self.complete_count,
            "incomplete_count": self.incomplete_count,
            "zero_support_count": self.zero_support_count,
            "elapsed_seconds": self.elapsed_seconds,
            "windows": [item.to_dict() for item in self.windows],
        }

    @property
    def gradient_vector(self) -> list[float] | None:
        if self.gradients is None:
            return None
        return [self.gradients.get(category, 0.0) for category in self.class_ids]

    @property
    def average_nll(self) -> float | None:
        return self.loss

    @property
    def mean_negative_log_likelihood(self) -> float | None:
        return self.loss

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=True)

    def raise_if_unusable(self) -> PairedBatchResult:
        if self.status == "no_valid_batch":
            raise NoValidBatch("no complete paired windows in batch")
        if self.status == "zero_support":
            raise ZeroSupportBatch(
                f"zero-support windows: {', '.join(self.zero_support_window_ids)}"
            )
        return self


def _category_mask(outcome: str, coordinate: int) -> bool:
    if outcome == OUTCOME_LEFT:
        return coordinate > 0
    if outcome == OUTCOME_RIGHT:
        return coordinate < 0
    if outcome == OUTCOME_TIE:
        return coordinate == 0
    raise PairedInputError(f"unknown outcome {outcome!r}")


def score_window(
    window: CanonicalWindow,
    catalog: VersionCatalog,
    class_ids: Sequence[str] | None = None,
) -> WindowResult:
    """Score one complete window and its per-window NLL gradients."""
    left_set = set(window.left_members)
    right_set = set(window.right_members)
    shared = [device_id for device_id in window.left_members if device_id in right_set]
    left_only = [device_id for device_id in window.left_members if device_id not in right_set]
    right_only = [device_id for device_id in window.right_members if device_id not in left_set]

    # Shared alarms appear in both counts and cancel in D = L - R.  They are
    # still reconciled above so duplicates are never treated as independent.
    factors: list[tuple[str, int, DeviceSpec, float]] = []
    for device_id in left_only:
        spec = catalog.require(device_id)
        q = adjusted_probability(spec.base_probability, spec.fixed_endpoint, catalog.offset_for(spec.category))
        factors.append((device_id, 1, spec, q))
    for device_id in right_only:
        spec = catalog.require(device_id)
        q = adjusted_probability(spec.base_probability, spec.fixed_endpoint, catalog.offset_for(spec.category))
        factors.append((device_id, -1, spec, q))

    right_count = len(right_only)
    left_count = len(left_only)
    low = -right_count
    size = left_count + right_count + 1
    zero_index = -low

    # Structural support: endpoint devices have only one possible Bernoulli
    # outcome; every non-fixed device has both outcomes at finite offsets.
    reachable = [False] * size
    reachable[zero_index] = True
    for _device_id, sign, spec, _q in factors:
        next_reachable = [False] * size
        for index, is_reachable in enumerate(reachable):
            if not is_reachable:
                continue
            # X=0 is possible when base p != 1.  For a fixed p=1 device q=1.
            if not spec.fixed_endpoint or spec.base_probability != 1.0:
                next_reachable[index] = True
            # X=1 is possible when base p != 0.  For a fixed p=0 device q=0.
            if not spec.fixed_endpoint or spec.base_probability != 0.0:
                shifted = index + sign
                if 0 <= shifted < size:
                    next_reachable[shifted] = True
        reachable = next_reachable

    probabilities = {
        OUTCOME_LEFT: 0.0,
        OUTCOME_RIGHT: 0.0,
        OUTCOME_TIE: 0.0,
    }
    dp = [0.0] * size
    dp[zero_index] = 1.0
    states: list[list[float]] = [dp.copy()]

    for _device_id, sign, _spec, q in factors:
        next_dp = [0.0] * size
        for index, probability in enumerate(dp):
            if probability == 0.0:
                continue
            next_dp[index] += probability * (1.0 - q)
            shifted = index + sign
            if 0 <= shifted < size:
                next_dp[shifted] += probability * q
        dp = next_dp
        states.append(dp.copy())

    for index, probability_value in enumerate(dp):
        coordinate = index + low
        if coordinate > 0:
            probabilities[OUTCOME_LEFT] += probability_value
        elif coordinate < 0:
            probabilities[OUTCOME_RIGHT] += probability_value
        else:
            probabilities[OUTCOME_TIE] += probability_value
    probabilities = {key: math.fsum([value]) for key, value in probabilities.items()}

    observed_probability = probabilities[window.outcome]
    supported = any(
        reachable[index] and _category_mask(window.outcome, index + low)
        for index in range(size)
    )
    zero_support = not supported or observed_probability <= 0.0
    nll = math.inf if zero_support else -math.log(observed_probability)
    if nll == 0.0:
        nll = 0.0

    base_result = WindowResult(
        window_id=window.window_id,
        observation=window.outcome,
        probabilities=probabilities,
        observed_probability=None if zero_support else observed_probability,
        nll=nll,
        gradient=None,
        shared_devices=shared,
        left_only_devices=left_only,
        right_only_devices=right_only,
        zero_support=zero_support,
    )
    if zero_support:
        return base_result

    if class_ids is None:
        class_ids = catalog.category_ids()
    probability_gradient = {category: 0.0 for category in class_ids}

    # Adjoint of P(observation category) with respect to final DP coefficients.
    adjoint = [0.0] * size
    for index in range(size):
        if _category_mask(window.outcome, index + low):
            adjoint[index] = 1.0

    for factor_index in range(len(factors) - 1, -1, -1):
        device_id, sign, spec, q = factors[factor_index]
        old_state = states[factor_index]
        current_adjoint = adjoint

        d_probability_d_q = 0.0
        for output_index, adjoint_value in enumerate(current_adjoint):
            if adjoint_value == 0.0:
                continue
            old_zero_index = output_index
            old_one_index = output_index - sign
            derivative_coefficient = old_state[old_one_index] if 0 <= old_one_index < size else 0.0
            derivative_coefficient -= old_state[old_zero_index] if 0 <= old_zero_index < size else 0.0
            d_probability_d_q += adjoint_value * derivative_coefficient

        if not spec.fixed_endpoint:
            d_q_d_offset = q * (1.0 - q)
            if spec.category in probability_gradient:
                probability_gradient[spec.category] += d_probability_d_q * d_q_d_offset
            else:
                probability_gradient[spec.category] = d_probability_d_q * d_q_d_offset

        previous_adjoint = [0.0] * size
        for output_index, adjoint_value in enumerate(current_adjoint):
            if adjoint_value == 0.0:
                continue
            previous_adjoint[output_index] += (1.0 - q) * adjoint_value
            old_index = output_index - sign
            if 0 <= old_index < size:
                previous_adjoint[old_index] += q * adjoint_value
        adjoint = previous_adjoint

    nll_gradient = {
        category: -(probability_gradient.get(category, 0.0) / observed_probability)
        for category in class_ids
    }
    # Remove signed zeros while retaining exact zero semantics.
    nll_gradient = {category: (0.0 if value == 0.0 else value) for category, value in nll_gradient.items()}
    base_result.gradient = nll_gradient
    return base_result


def _evaluate_parsed(
    parsed: ParsedBatch,
    catalog: VersionCatalog,
    repartition: str,
    started_at: float | None = None,
) -> PairedBatchResult:
    class_ids = catalog.category_ids()
    complete_ids = [window.window_id for window in parsed.windows]

    if not parsed.windows:
        return PairedBatchResult(
            status="no_valid_batch",
            loss=None,
            gradients=None,
            class_ids=class_ids,
            complete_window_ids=[],
            incomplete_windows=parsed.incomplete,
            zero_support_window_ids=[],
            windows=[],
            repartition=repartition,
            revision=catalog.revision,
            complete_count=0,
            incomplete_count=len(parsed.incomplete),
            zero_support_count=0,
            elapsed_seconds=(time.perf_counter() - started_at) if started_at is not None else None,
        )

    window_results = [score_window(window, catalog, class_ids) for window in parsed.windows]
    zero_ids = [result.window_id for result in window_results if result.zero_support]

    if zero_ids:
        return PairedBatchResult(
            status="zero_support",
            loss=math.inf,
            gradients=None,
            class_ids=class_ids,
            complete_window_ids=complete_ids,
            incomplete_windows=parsed.incomplete,
            zero_support_window_ids=zero_ids,
            windows=window_results,
            repartition=repartition,
            revision=catalog.revision,
            complete_count=len(parsed.windows),
            incomplete_count=len(parsed.incomplete),
            zero_support_count=len(zero_ids),
            elapsed_seconds=(time.perf_counter() - started_at) if started_at is not None else None,
        )

    count = len(window_results)
    loss = math.fsum(result.nll for result in window_results) / count
    if loss == 0.0:
        loss = 0.0
    gradients = {
        category: math.fsum(
            result.gradient[category] for result in window_results if result.gradient is not None
        )
        / count
        for category in class_ids
    }
    gradients = {category: (0.0 if value == 0.0 else value) for category, value in gradients.items()}

    return PairedBatchResult(
        status="valid",
        loss=loss,
        gradients=gradients,
        class_ids=class_ids,
        complete_window_ids=complete_ids,
        incomplete_windows=parsed.incomplete,
        zero_support_window_ids=[],
        windows=window_results,
        repartition=repartition,
        revision=catalog.revision,
        complete_count=count,
        incomplete_count=len(parsed.incomplete),
        zero_support_count=0,
        elapsed_seconds=(time.perf_counter() - started_at) if started_at is not None else None,
    )


def evaluate_batch(
    batch: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    *,
    windows: Iterable[Mapping[str, Any]] | None = None,
    receipts: Iterable[Any] | Mapping[str, Any] | None = None,
    version: Mapping[str, Any] | VersionCatalog | None = None,
    devices: Mapping[str, Any] | None = None,
    class_offsets: Mapping[str, Any] | None = None,
    device_classes: Mapping[str, str] | None = None,
    observations: Mapping[str, str] | None = None,
    catalog: VersionCatalog | None = None,
    repartition: str = "auto",
) -> PairedBatchResult:
    """Evaluate a complete paired-calibration batch.

    The flexible input may be a JSON-like mapping containing ``version`` /
    ``devices`` / ``class_offsets`` and either ``windows`` or ``receipts``.
    Convenience keyword arguments accept a window list or receipt list directly.
    """
    started_at = time.perf_counter()
    payload: dict[str, Any] = {}
    if windows is not None:
        payload["windows"] = list(windows)
    elif receipts is not None:
        payload["receipts"] = receipts
    elif batch is not None:
        if isinstance(batch, Mapping):
            payload = dict(batch)
        elif isinstance(batch, Iterable) and not isinstance(batch, (str, bytes)):
            payload["windows"] = list(batch)
        else:
            raise PairedInputError("batch must be a mapping or an iterable of windows")

    if version is not None:
        payload["version"] = version
    if devices is not None:
        payload["devices"] = devices
    if class_offsets is not None:
        payload["class_offsets"] = class_offsets
    if device_classes is not None:
        payload["device_classes"] = device_classes
    if observations is not None:
        payload["observations"] = observations

    if catalog is None and isinstance(version, VersionCatalog):
        catalog = version
    if catalog is None:
        catalog = build_catalog(payload) if payload else VersionCatalog()
    elif not isinstance(catalog, VersionCatalog):
        catalog = build_catalog(payload)

    if observations is None and isinstance(payload.get("observations"), Mapping):
        observations = payload["observations"]

    strategy = _normalize_strategy(repartition)
    has_windows = bool(_first(payload, WINDOW_KEYS))
    has_receipts = bool(_first(payload, RECEIPT_KEYS))

    if strategy == "auto":
        strategy = "direct" if has_windows and not has_receipts else "by_window"
    elif strategy == "direct":
        if not has_windows:
            raise PairedInputError("repartition='direct' requires a windows list")
    elif strategy in ("by_window", "by_side"):
        if not (has_receipts or has_windows):
            raise PairedInputError("batch has neither windows nor receipts")
        # Window records are expanded into the same fragment receipt model.

    fragments: list[Fragment] = []
    if has_windows:
        window_records = _first(payload, WINDOW_KEYS)
        for record in _record_iterable(window_records):
            fragments.extend(parse_record(record, catalog, observations))
    if has_receipts and strategy != "direct":
        receipt_records = _first(payload, RECEIPT_KEYS)
        for record in _record_iterable(receipt_records):
            fragments.extend(parse_record(record, catalog, observations))

    # If both representations were supplied, receipt fragments are the
    # repartitioned view and window fragments are the centralized view; do not
    # silently double them.  Explicit direct mode uses windows only.
    if has_windows and has_receipts and strategy != "direct":
        fragments = []
        for record in _record_iterable(_first(payload, RECEIPT_KEYS)):
            fragments.extend(parse_record(record, catalog, observations))

    parsed = assemble_windows(fragments, strategy if strategy != "direct" else "by_window")
    return _evaluate_parsed(parsed, catalog, strategy, started_at)


def evaluate_windows(
    windows: Iterable[Mapping[str, Any]],
    version: Mapping[str, Any] | VersionCatalog | None = None,
    *,
    devices: Mapping[str, Any] | None = None,
    class_offsets: Mapping[str, Any] | None = None,
    device_classes: Mapping[str, str] | None = None,
    observations: Mapping[str, str] | None = None,
) -> PairedBatchResult:
    """Convenience entry for centralized canonical paired windows."""
    return evaluate_batch(
        windows=windows,
        version=version,
        devices=devices,
        class_offsets=class_offsets,
        device_classes=device_classes,
        observations=observations,
        repartition="direct",
    )


def evaluate_receipts(
    receipts: Iterable[Any] | Mapping[str, Any],
    version: Mapping[str, Any] | VersionCatalog | None = None,
    *,
    observations: Mapping[str, str] | None = None,
    strategy: str = "by_window",
    devices: Mapping[str, Any] | None = None,
    class_offsets: Mapping[str, Any] | None = None,
    device_classes: Mapping[str, str] | None = None,
) -> PairedBatchResult:
    """Convenience entry for arrival receipts, with selectable regrouping."""
    return evaluate_batch(
        receipts=receipts,
        version=version,
        observations=observations,
        devices=devices,
        class_offsets=class_offsets,
        device_classes=device_classes,
        repartition=strategy,
    )


calibrate_paired_batch = evaluate_batch
"""Alias for :func:`evaluate_batch` with a calibration-oriented name."""


def enumerate_window_reference(
    window: CanonicalWindow,
    catalog: VersionCatalog,
    *,
    include_gradients: bool = True,
) -> dict[str, Any]:
    """Exhaustive 2^union reference for small windows (mostly for tests).

    Unlike the production DP, this enumerates one indicator per unique device
    and evaluates both roster counts using that shared indicator.  It also
    returns an independent analytic class gradient from path score identities.
    """
    left_set = set(window.left_members)
    right_set = set(window.right_members)
    union = list(dict.fromkeys([*window.left_members, *window.right_members]))
    specs: list[tuple[str, DeviceSpec, float]] = []
    for device_id in union:
        spec = catalog.require(device_id)
        q = adjusted_probability(spec.base_probability, spec.fixed_endpoint, catalog.offset_for(spec.category))
        specs.append((device_id, spec, q))

    probabilities = {OUTCOME_LEFT: 0.0, OUTCOME_RIGHT: 0.0, OUTCOME_TIE: 0.0}
    gradient = {category: 0.0 for category in catalog.category_ids()} if include_gradients else None

    for mask in range(1 << len(specs)):
        path_probability = 1.0
        left_count = 0
        right_count = 0
        scores: dict[str, float] = {}
        for index, (device_id, spec, q) in enumerate(specs):
            occurred = bool((mask >> index) & 1)
            if occurred:
                path_probability *= q
                score = 1.0 - q
            else:
                path_probability *= 1.0 - q
                score = -q
            scores[spec.category] = scores.get(spec.category, 0.0) + score
            if device_id in left_set and occurred:
                left_count += 1
            if device_id in right_set and occurred:
                right_count += 1
        difference = left_count - right_count
        outcome = OUTCOME_LEFT if difference > 0 else OUTCOME_RIGHT if difference < 0 else OUTCOME_TIE
        probabilities[outcome] += path_probability
        if gradient is not None and outcome == window.outcome:
            for category, score in scores.items():
                gradient[category] = gradient.get(category, 0.0) + path_probability * score

    observed = probabilities[window.outcome]
    nll = -math.log(observed) if observed > 0 else math.inf
    nll_gradient = None if observed <= 0 else {
        category: -(gradient.get(category, 0.0) / observed) for category in catalog.category_ids()
    }
    return {
        "probabilities": probabilities,
        "observed_probability": observed,
        "nll": nll,
        "gradient": nll_gradient,
        "probability_gradient": gradient,
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate paired roster alarm calibration batch")
    parser.add_argument("--input", "-i", help="JSON batch file (default: stdin)")
    parser.add_argument("--output", "-o", help="Write JSON result to file (default: stdout)")
    parser.add_argument(
        "--repartition",
        choices=("auto", "direct", "by_window", "by_side"),
        default="auto",
        help="Input regrouping strategy",
    )
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = json.loads(__import__("sys").stdin.read())

    result = evaluate_batch(payload, repartition=args.repartition)
    text = result.to_json()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
