"""Bind named observations to the canonical event positions."""


def bind(snapshot, outcomes):
    positions = tuple(sorted(
        (snapshot.position(name), flag) for name, flag in outcomes.items()
    ))
    if any(type(flag) is not bool for _, flag in positions):
        raise TypeError("outcomes must be booleans")
    return positions
