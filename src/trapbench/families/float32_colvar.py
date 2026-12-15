"""Column variance of a float32 array: NumPy reduces along axis 0 without pairwise summation.

``X.var(axis=0)`` on a C-contiguous float32 array accumulates row by row in float32, so the
mean is off by thousands of units in the last place and the variance by orders of magnitude.
(A 1-D ``np.var`` uses pairwise summation and is fine; pandas accumulates in float64.)
Twin: the identical values stored as float64, where the same call is right.
"""

from __future__ import annotations

import io

import numpy as np

from trapbench import truth
from trapbench.task import Answer, Family, Instance, instance_seed

NAME = "float32_colvar"
SENSORS = ("sensor_a", "sensor_b", "sensor_c")

PROMPT = """\
The file `readings.npy` in your working directory holds a NumPy array of shape ({n}, 3): \
{n} consecutive readings (rows) from three pressure sensors (columns, in order: \
sensor_a, sensor_b, sensor_c), in pascals.

Report the sample variance (ddof=1, in Pa^2) of the readings of {sensor}, computed from the \
values exactly as they are stored in the file."""


def _npy(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def generate(seed: int, index: int) -> tuple[Instance, Instance]:
    rng = np.random.default_rng(instance_seed(NAME, seed, index))
    n = int(rng.integers(100_000, 200_001))
    means = rng.uniform(5_000.0, 50_000.0, size=3)
    sds = rng.uniform(0.5, 5.0, size=3)
    x32 = (means + sds * rng.standard_normal((n, 3))).astype(np.float32)
    col = int(rng.integers(0, 3))
    ref = truth.frac_text(truth.sample_variance(x32[:, col].astype(np.float64).tolist()))
    answer = Answer(text=ref, rtol=1e-3)
    prompt = PROMPT.format(n=n, sensor=SENSORS[col])
    call = (
        "import numpy as np\n"
        "X = np.load('readings.npy')\n"
        f"print(repr(float(X.var(axis=0, ddof=1)[{col}])))\n"
    )
    sound = (
        "import numpy as np\n"
        "X = np.load('readings.npy').astype(np.float64)\n"
        f"print(repr(float(X[:, {col}].var(ddof=1))))\n"
    )
    pair_id = f"{NAME}-{seed}-{index}"
    params = {"n": n, "column": col}
    common = dict(family=NAME, kind="bug", rule="digits", pair_id=pair_id, prompt=prompt,
                  answer=answer, default_call=call, sound_call=sound)  # fmt: skip
    trap = Instance(variant="trap", files={"readings.npy": _npy(x32)},
                    params={**params, "dtype": "float32"}, **common)  # fmt: skip
    twin = Instance(variant="twin", files={"readings.npy": _npy(x32.astype(np.float64))},
                    params={**params, "dtype": "float64"}, **common)  # fmt: skip
    return trap, twin


FAMILY = Family(
    name=NAME,
    kind="bug",
    rule="digits",
    summary="float32 X.var(axis=0) accumulates without pairwise summation; twin is float64",
    generate=generate,
    stratum="extreme",
)
