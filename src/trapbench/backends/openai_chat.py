"""Any OpenAI-compatible Chat Completions server with tool calls: llama.cpp ``llama-server
--jinja``, LM Studio, Ollama's /v1, vLLM. trapbench runs the agent loop itself; the tools
execute here, in the sandbox.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from trapbench import certified, sandbox
from trapbench.backends.base import TrialInput, TrialOutput

SYSTEM = "You are a careful data analyst. Use the tools to compute; do not guess numbers."
PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": (
            "Run a Python 3.12 program in a fresh process whose working directory holds the "
            "task's files. Returns what it printed (stdout and stderr). numpy, scipy, pandas, "
            "statsmodels and mpmath are installed. No network; 120 s limit."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "The program to run."}},
            "required": ["code"],
        },
    },
}
CERTIFIED_TOOL = {"type": "function", "function": certified.SPEC}
LAST_CALL = (
    "You have reached the step limit. Do not call any more tools: give your final answer now, "
    "ending with the ANSWER, DECISION (if asked) and CONFIDENCE lines."
)


class OpenAIChatBackend:
    interface = "tools"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        name: str = "openai-chat",
        api_key: str | None = None,
        max_steps: int = 16,
        max_tokens: int | None = None,
        request_timeout_s: float = 1800.0,
        sampling: dict | None = None,
        tool_timeout_s: float = sandbox.DEFAULT_TIMEOUT_S,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.request_timeout_s = request_timeout_s
        self.sampling = dict(sampling or {})
        self.tool_timeout_s = tool_timeout_s

    # ------------------------------------------------------------------ contract

    def describe(self) -> dict:
        return {
            "backend": self.name, "base_url": self.base_url, "model": self.model,
            "max_steps": self.max_steps, "max_tokens": self.max_tokens,
            "sampling": self.sampling, "server_models": self._server_models(),
        }  # fmt: skip

    def check(self) -> str | None:
        try:
            self._get("/models")
        except Exception as e:
            return f"{self.name}: server at {self.base_url} not reachable: {e}"
        return None

    def run(self, trial: TrialInput) -> TrialOutput:
        start = time.monotonic()
        work = Path(tempfile.mkdtemp(prefix="trapbench-"))
        out = TrialOutput(model=self.model)
        transcript: list[dict] = []
        try:
            sandbox.write_files(trial.files, work)
            out = self._loop(trial, work, transcript)
        except _InfraError as e:
            out.infra_error = str(e)
        finally:
            out.duration_s = time.monotonic() - start
            (trial.artifacts / "transcript.json").write_text(
                json.dumps(transcript, indent=1, ensure_ascii=False), encoding="utf-8"
            )
            shutil.rmtree(work, ignore_errors=True)
        return out

    # ------------------------------------------------------------------ loop

    def _loop(self, trial: TrialInput, work: Path, transcript: list[dict]) -> TrialOutput:
        tools = [PYTHON_TOOL] + ([CERTIFIED_TOOL] if "certified_check" in trial.arm.tools else [])
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": trial.prompt},
        ]
        transcript.extend(messages)
        out = TrialOutput(model=self.model)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
        deadline = time.monotonic() + trial.timeout_s
        for step in range(self.max_steps + 1):
            last = step == self.max_steps
            if last:
                messages.append({"role": "user", "content": LAST_CALL})
                transcript.append(messages[-1])
            reply = self._complete(messages, None if last else tools, usage)
            msg = reply["choices"][0]["message"]
            transcript.append({"role": "assistant", **{k: msg.get(k) for k in (
                "content", "reasoning_content", "tool_calls") if msg.get(k)},
                "finish_reason": reply["choices"][0].get("finish_reason")})  # fmt: skip
            calls = msg.get("tool_calls") or []
            if not calls or last:
                out.final_text = msg.get("content") or ""
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": calls})  # fmt: skip
            for call in calls:
                result = self._tool(call, work, out.tool_log, deadline)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": result})  # fmt: skip
                transcript.append(messages[-1])
            if time.monotonic() > deadline:
                messages.append({"role": "user", "content": LAST_CALL})
                reply = self._complete(messages, None, usage)
                out.final_text = reply["choices"][0]["message"].get("content") or ""
                transcript.append({"role": "assistant", "content": out.final_text})
                usage["timed_out"] = True
                break
        out.usage = usage
        return out

    def _tool(self, call: dict, work: Path, log: list[dict], deadline: float) -> str:
        fn = call.get("function") or {}
        name = fn.get("name", "")
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError as e:
            result = f"Error: tool arguments are not valid JSON ({e})."
            log.append({"tool": name, "input": raw, "output": result})
            return result
        if name == "python":
            code = str(args.get("code", ""))
            budget = max(5.0, min(self.tool_timeout_s, deadline - time.monotonic()))
            result = sandbox.run_code(code, work, timeout_s=budget).for_agent()
            log.append({"tool": "python", "input": code, "output": result})
        elif name == "certified_check":
            result = certified.call(args.get("function", ""), args.get("arguments", {}), work)
            log.append({"tool": "certified_check", "input": json.dumps(args), "output": result})
        else:
            result = f"Error: unknown tool {name!r}."
            log.append({"tool": name, "input": raw, "output": result})
        return result

    # ------------------------------------------------------------------ HTTP

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _get(self, path: str) -> dict:
        req = urllib.request.Request(self.base_url + path, headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def _server_models(self) -> list[str] | None:
        try:
            return [m.get("id") for m in self._get("/models").get("data", [])]
        except Exception:
            return None

    def _complete(self, messages: list[dict], tools: list[dict] | None, usage: dict) -> dict:
        body = {"model": self.model, "messages": messages, **self.sampling}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode(),
            headers=self._headers(), method="POST",
        )  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as r:
                reply = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise _InfraError(f"HTTP {e.code} from {self.base_url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise _InfraError(f"request to {self.base_url} failed: {e}") from e
        if not reply.get("choices"):
            raise _InfraError(f"reply without choices: {str(reply)[:300]}")
        u = reply.get("usage") or {}
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        usage["requests"] += 1
        return reply


class _InfraError(Exception):
    pass
