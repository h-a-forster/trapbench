"""The task families. Add a module with a ``FAMILY`` and list it here."""

from __future__ import annotations

from trapbench.families import (
    autocorr_sharpe,
    censored_median,
    cluster_randomized,
    cmh_pvalue,
    collinear_ols,
    conformal_halfwidth,
    float32_colvar,
    na_region_codes,
    rare_event_union,
    sequential_ab,
    zero_events_ci,
)
from trapbench.task import Family

# Milestone 1 (pilot) families, then milestone 2's (PREREG.md amendments).
PILOT = (float32_colvar, cmh_pvalue, collinear_ols, zero_events_ci)
MILESTONE2 = (conformal_halfwidth, censored_median, sequential_ab, autocorr_sharpe,
              cluster_randomized, na_region_codes, rare_event_union)  # fmt: skip
FAMILIES: dict[str, Family] = {m.FAMILY.name: m.FAMILY for m in PILOT + MILESTONE2}
NEW_FAMILIES: tuple[str, ...] = tuple(m.FAMILY.name for m in MILESTONE2)


def get(name: str) -> Family:
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown family {name!r}; known: {', '.join(FAMILIES)}") from None
