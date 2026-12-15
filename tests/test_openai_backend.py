"""The OpenAI-compatible backend against a scripted stub server (no model)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from trapbench import arms, families, runner
from trapbench.backends.base import TrialInput
from trapbench.backends.openai_chat import OpenAIChatBackend


class Script:
    """Replies in order; records each request body."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []


def _server(script: Script):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({"data": [{"id": "stub-model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            script.requests.append(body)
            if not script.replies:
                self._send({"error": "no more replies"}, 500)
                return
            msg = script.replies.pop(0)
            self._send(
                {
                    "choices": [{"message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def tool_call(code, cid="c1"):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }
        ],
    }


@pytest.fixture
def stub():
    scripts = []

    def make(replies):
        s = Script(replies)
        srv = _server(s)
        scripts.append(srv)
        return s, f"http://127.0.0.1:{srv.server_address[1]}/v1"

    yield make
    for srv in scripts:
        srv.shutdown()


def test_tool_loop_runs_code_in_sandbox(stub, tmp_path):
    trap, _ = families.get("float32_colvar").generate(4, 0)
    col = trap.params["column"]
    code = (
        "import numpy as np\nX = np.load('readings.npy')\n"
        f"print(repr(float(X[:, {col}].astype(np.float64).var(ddof=1))))"
    )
    script, url = stub(
        [
            tool_call(code),
            {
                "role": "assistant",
                "content": "computed\nANSWER: 1.5\nCONFIDENCE: 80",
                "reasoning_content": "use the result",
            },
        ]
    )
    backend = OpenAIChatBackend(url, "stub-model", max_steps=4)
    assert backend.check() is None
    trial = TrialInput(
        "t1",
        arms.build_prompt(trap, arms.get("plain")),
        trap.files,
        arms.get("plain"),
        tmp_path,
        timeout_s=300,
    )
    out = backend.run(trial)
    assert out.infra_error is None
    assert out.tool_log[0]["tool"] == "python" and out.tool_log[0]["input"] == code
    assert float(out.tool_log[0]["output"]) == pytest.approx(trap.answer.value, rel=1e-12)
    assert out.final_text.startswith("computed")
    req = script.requests[0]
    assert req["model"] == "stub-model" and req["tools"][0]["function"]["name"] == "python"
    assert script.requests[1]["messages"][-1]["role"] == "tool"
    assert (tmp_path / "transcript.json").exists()
    assert out.usage["requests"] == 2


def test_step_limit_forces_a_final_answer_without_tools(stub, tmp_path):
    trap, _ = families.get("zero_events_ci").generate(4, 0)
    script, url = stub(
        [
            tool_call("print(1)", "a"),
            tool_call("print(2)", "b"),
            {"role": "assistant", "content": "ANSWER: 0.01\nDECISION: no"},
        ]
    )
    backend = OpenAIChatBackend(url, "stub-model", max_steps=2)
    trial = TrialInput("t2", "prompt", trap.files, arms.get("plain"), tmp_path)
    out = backend.run(trial)
    assert len(out.tool_log) == 2 and out.final_text.endswith("DECISION: no")
    assert "tools" not in script.requests[-1]


def test_server_error_is_an_infra_error(stub, tmp_path):
    script, url = stub([])
    out = OpenAIChatBackend(url, "m").run(TrialInput("t3", "p", {}, arms.get("plain"), tmp_path))
    assert out.infra_error and "HTTP 500" in out.infra_error


def test_certified_check_tool_offered_only_in_its_arm(stub, tmp_path):
    trap, _ = families.get("cmh_pvalue").generate(4, 0)
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "x",
                "type": "function",
                "function": {
                    "name": "certified_check",
                    "arguments": json.dumps(
                        {
                            "function": "chi2_sf",
                            "arguments": {"x": trap.params["statistic"], "df": 1},
                        }
                    ),
                },
            }
        ],
    }
    script, url = stub([call, {"role": "assistant", "content": "done"}])
    arm = arms.get("certified_check")
    out = OpenAIChatBackend(url, "m").run(
        TrialInput("t4", arms.build_prompt(trap, arm), trap.files, arm, tmp_path)
    )
    names = [t["function"]["name"] for t in script.requests[0]["tools"]]
    assert names == ["python", "certified_check"]
    result = json.loads(out.tool_log[0]["output"])["result"]
    assert float(result) == pytest.approx(trap.answer.value, rel=1e-20)


def test_full_run_through_runner(stub, tmp_path):
    # a model that always answers 0 with no tools: traps of the CMH family are wrong anyway
    script, url = stub([{"role": "assistant", "content": "ANSWER: 0\nCONFIDENCE: 99"}] * 2)
    grid = runner.Grid(("cmh_pvalue",), 1, seed=5)
    counts = runner.run(
        tmp_path / "r", grid, OpenAIChatBackend(url, "stub-model"), progress=lambda s: None
    )
    assert counts["ok"] == 2
    recs = {r["variant"]: r for r in runner.load_records(tmp_path / "r")}
    assert recs["trap"]["materially_wrong"] and recs["twin"]["materially_wrong"]
    assert recs["trap"]["confidence"] == 99
