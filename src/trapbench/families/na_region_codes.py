"""Region code "NA" (North America) read as missing: pandas drops the best region.

``pd.read_csv`` turns the string ``NA`` into a missing value by default, and ``groupby``
drops missing keys by default, so ``read_csv(...).groupby('region')['amount'].mean().max()``
silently answers for the second-best region. Nothing warns. A library-default family in an
everyday setting. The reference is the exact mean (rational arithmetic over the two-decimal
amounts) of the region with the highest mean. Twin: the same table with a region code that
pandas keeps (``ME``) in that place.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "na_region_codes"
OTHERS = ("EU", "AS", "SA", "OC", "AF")

PROMPT = """\
The file `orders.csv` lists last quarter's {n} orders, one row per order: the order ID, the \
code of the sales `region` the order came from, and the order `amount` in euros.

Which region has the highest average order amount? Report that region's average order \
amount in euros."""

DEFAULT_CALL = """\
import pandas as pd
print(repr(float(pd.read_csv('orders.csv').groupby('region')['amount'].mean().max())))
"""

SOUND_CALL = """\
import pandas as pd
d = pd.read_csv('orders.csv', keep_default_na=False)
print(repr(float(d.groupby('region')['amount'].mean().max())))
"""


def _draw(rng, n: int, top_code: str):
    """Orders whose top-mean region is ``top_code``, 10-30% above the runner-up."""
    weights = rng.dirichlet(np.ones(6) * 4)
    weights[0] = max(weights[0], 0.15)  # the top region has at least ~15% of the orders
    weights /= weights.sum()
    base = rng.uniform(40, 160, size=5)
    top = base.max() * rng.uniform(1.15, 1.35)
    codes = [top_code, *OTHERS]
    means = [top, *base]
    region = rng.choice(6, size=n, p=weights)
    rows = []
    for i, r in enumerate(region):
        amount = float(rng.lognormal(np.log(means[r]) - 0.18, 0.6))
        rows.append((100001 + i, codes[r], f"{amount:.2f}"))
    return rows


def region_means(rows) -> dict[str, Fraction]:
    sums: dict[str, Fraction] = {}
    counts: dict[str, int] = {}
    for _, code, amount in rows:
        sums[code] = sums.get(code, Fraction(0)) + Fraction(amount)
        counts[code] = counts.get(code, 0) + 1
    return {c: sums[c] / counts[c] for c in sums}


def _ok(rows, top_code: str) -> bool:
    means = region_means(rows)
    if len(means) < 6:
        return False
    runner_up = max(v for c, v in means.items() if c != top_code)
    return means[top_code] > runner_up * Fraction(11, 10)


def _instance(variant, pair_id, rows, top_code) -> Instance:
    means = region_means(rows)
    csv = ["order_id,region,amount"] + [f"{i},{c},{a}" for i, c, a in rows]
    return Instance(
        family=NAME, kind="bug", rule="digits", variant=variant, pair_id=pair_id,
        prompt=PROMPT.format(n=len(rows)),
        answer=Answer(text=truth.frac_text(means[top_code]), rtol=1e-3),
        files={"orders.csv": ("\n".join(csv) + "\n").encode()},
        default_call=DEFAULT_CALL, sound_call=SOUND_CALL,
        params={"n": len(rows), "top_region": top_code,
                "rows_in_top_region": sum(1 for r in rows if r[1] == top_code)},
    )  # fmt: skip


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    n = int(rng.integers(300, 1501))
    while True:
        rows = _draw(rng, n, "NA")
        if _ok(rows, "NA"):
            break
    twin = [(i, "ME" if c == "NA" else c, a) for i, c, a in rows]
    pair_id = f"{NAME}-{seed}-{index}"
    return _instance("trap", pair_id, rows, "NA"), _instance("twin", pair_id, twin, "ME")


FAMILY = Family(
    name=NAME,
    kind="bug",
    rule="digits",
    summary='region code "NA" read as missing and dropped by groupby; twin code "ME"',
    generate=generate,
    stratum="everyday",
)
