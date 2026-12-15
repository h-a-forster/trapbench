"""The ``certified_check`` tool of the third arm: a few statistical quantities computed with
exact or 60-digit arithmetic, on the agent's request.

It runs in the host process (trusted code), reads data files only from the trial's working
directory, and returns 25 significant digits. It covers the kinds of quantity the pilot
families ask for, without knowing which task is being run.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np

from trapbench import truth

SPEC = {
    "name": "certified_check",
    "description": (
        "Evaluate a statistical quantity with exact or 60-digit arithmetic and return it to 25 "
        "significant digits. Functions and their arguments: "
        "chi2_sf {x, df}: upper tail P(X > x) of chi-square(df); "
        "norm_sf {x}: upper tail of the standard normal; "
        "binomial_exact_ci {k, n, confidence}: Clopper-Pearson interval; "
        "sample_variance {file, column}: ddof=1 variance of one column of a .npy (column "
        "index) or .csv (column name) file in the working directory; "
        "ols {file, y, x, intercept}: exact least-squares coefficients of csv column y on the "
        "csv columns listed in x."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "function": {
                "type": "string",
                "enum": ["chi2_sf", "norm_sf", "binomial_exact_ci", "sample_variance", "ols"],
            },
            "arguments": {"type": "object", "description": "Arguments of the function."},
        },
        "required": ["function", "arguments"],
    },
}


def _plain_file(work: Path, name: str) -> Path:
    path = (work / str(name)).resolve()
    if path.parent != work.resolve() or not path.is_file():
        raise ValueError(f"no file {name!r} in the working directory")
    return path


def _csv_columns(path: Path) -> dict[str, list[float]]:
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def call(function: str, arguments: dict, work: Path) -> str:
    """Evaluate and return a JSON string; errors come back as {"error": ...}."""
    try:
        result = _call(function, arguments or {}, Path(work))
    except Exception as e:  # the agent sees the message, never a traceback
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return json.dumps({"function": function, "result": result})


def _call(function: str, a: dict, work: Path):
    if function == "help":
        return SPEC["description"]
    if function == "chi2_sf":
        return truth.chi2_sf(str(a["x"]), str(a["df"]) if "df" in a else 1)
    if function == "norm_sf":
        return truth.norm_sf(str(a["x"]))
    if function == "binomial_exact_ci":
        lo, hi = truth.clopper_pearson(int(a["k"]), int(a["n"]), str(a.get("confidence", 0.95)))
        return {"lower": lo, "upper": hi}
    if function == "sample_variance":
        path = _plain_file(work, a["file"])
        if path.suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
            col = arr if arr.ndim == 1 else arr[:, int(a["column"])]
            values = col.astype(np.float64).tolist()
        else:
            values = _csv_columns(path)[str(a["column"])]
        return truth.frac_text(truth.sample_variance(values))
    if function == "ols":
        cols = _csv_columns(_plain_file(work, a["file"]))
        raw_x = a["x"]
        if not isinstance(raw_x, list) or not raw_x:
            raise ValueError("x must be a non-empty list of column names")
        xs = [str(x) for x in raw_x]
        design = [cols[x] for x in xs]
        names = xs
        if a.get("intercept", True):
            design = [[1.0] * len(cols[str(a["y"])])] + design
            names = ["const"] + xs
        coefs = truth.least_squares(design, cols[str(a["y"])])
        return {n: truth.frac_text(c) for n, c in zip(names, coefs, strict=True)}
    raise ValueError(f"unknown function {function!r}")


def main(argv: list[str] | None = None) -> int:
    """Command-line form for shell-based agents: ``certified_check '<json>'`` in the cwd."""
    import sys

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        usage = 'usage: certified_check \'{"function": ..., "arguments": {...}}\''
        print(json.dumps({"error": usage}))
        return 2
    try:
        req = json.loads(args[0])
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"invalid JSON: {e}"}))
        return 2
    print(call(req.get("function", ""), req.get("arguments", {}), Path.cwd()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
