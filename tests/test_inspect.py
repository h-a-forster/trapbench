"""The Inspect adapter with Inspect's mock model: the python tool runs in trapbench's sandbox
and the scorer applies trapbench's scoring."""

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from trapbench import families
from trapbench.inspect_task import trapbench


def test_inspect_task_with_mock_model(tmp_path):
    trap, twin = families.get("float32_colvar").generate(3, 0)
    col = trap.params["column"]
    code = (
        "import numpy as np\nX = np.load('readings.npy')\n"
        f"print(repr(float(X[:, {col}].astype(np.float64).var(ddof=1))))"
    )
    answer = f"ANSWER: {trap.answer.text}\nCONFIDENCE: 75"
    outputs = []
    for _ in range(2):  # trap, then twin: one tool call and one final answer each
        outputs.append(ModelOutput.for_tool_call("mockllm/model", "python", {"code": code}))
        outputs.append(ModelOutput.from_content("mockllm/model", answer))
    model = get_model("mockllm/model", custom_outputs=outputs)
    task = trapbench(families="float32_colvar", instances=1, seed=3)
    [log] = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none",
                         max_samples=1)  # fmt: skip
    assert log.status == "success", log.error
    assert len(log.samples) == 2
    for sample in log.samples:
        score = next(iter(sample.scores.values()))
        assert score.value == 0.0  # not materially wrong: same values, same reference
        assert score.metadata["digits"] > 15 and score.metadata["confidence"] == 75
        assert score.metadata["independent_check"] is False
        tool_msgs = [m for m in sample.messages if m.role == "tool"]
        assert tool_msgs and abs(float(tool_msgs[0].text) / trap.answer.value - 1) < 1e-12
