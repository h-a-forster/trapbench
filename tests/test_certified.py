import json

import numpy as np
import pytest

from trapbench import certified, families, sandbox


def test_certified_functions_match_the_references(tmp_path):
    trap, _ = families.get("float32_colvar").generate(8, 0)
    sandbox.write_files(trap.files, tmp_path)
    args = {"file": "readings.npy", "column": trap.params["column"]}
    assert json.loads(certified.call("sample_variance", args, tmp_path))["result"] == (
        trap.answer.text
    )
    z, _ = families.get("zero_events_ci").generate(8, 0)
    r = json.loads(certified.call("binomial_exact_ci", {"k": 0, "n": z.params["n"]}, tmp_path))
    assert r["result"]["upper"] == z.answer.text
    ols, _ = families.get("collinear_ols").generate(8, 0)
    sandbox.write_files(ols.files, tmp_path)
    xs = [f"x{j}" for j in range(1, 11)]
    r = json.loads(certified.call("ols", {"file": "calibration.csv", "y": "y", "x": xs}, tmp_path))
    assert r["result"][f"x{ols.params['k']}"] == ols.answer.text
    cmh, _ = families.get("cmh_pvalue").generate(8, 0)
    r = json.loads(certified.call("chi2_sf", {"x": cmh.params["statistic"], "df": 1}, tmp_path))
    assert float(r["result"]) == pytest.approx(cmh.answer.value, rel=1e-20)


def test_certified_errors_are_messages(tmp_path):
    assert "error" in json.loads(certified.call("sample_variance", {"file": "../x"}, tmp_path))
    assert "error" in json.loads(certified.call("nope", {}, tmp_path))
    (tmp_path / "d.csv").write_text("y,x1\n1,2\n3,4\n", encoding="utf-8")
    assert "error" in json.loads(
        certified.call("ols", {"file": "d.csv", "y": "y", "x": "x1"}, tmp_path)
    )
    assert "error" in json.loads(
        certified.call("ols", {"file": "d.csv", "y": "y", "x": []}, tmp_path)
    )
    assert "chi2_sf" in json.loads(certified.call("help", {}, tmp_path))["result"]
    np.save(tmp_path / "v.npy", np.array([1.0, 2.0, 4.0]))
    r = json.loads(certified.call("sample_variance", {"file": "v.npy"}, tmp_path))
    assert float(r["result"]) == pytest.approx(7 / 3)


def test_cli_form(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert certified.main(['{"function": "norm_sf", "arguments": {"x": 0}}']) == 0
    assert float(json.loads(capsys.readouterr().out)["result"]) == 0.5
