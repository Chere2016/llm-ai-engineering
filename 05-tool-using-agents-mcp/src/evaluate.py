"""Run the 20 multi-step tasks with an agent and check every result in code.

  uv run python -m src.evaluate local     Qwen3 4B through Ollama
  uv run python -m src.evaluate gemini    Gemini 3.1 Flash-Lite (needs GEMINI_API_KEY)
  uv run python -m src.evaluate gemini 9 10   run only tasks 9 and 10 again (after a server error) and update the results

A task succeeds when the final answer contains every expected fact, and, for the note tasks, the note
was saved (or not saved) as the user decided. Results: outputs/results/tasks_<model>.csv and
outputs/results/steps_<model>.json (every tool call, to study the failures).
"""

import json
import re
import shutil
import sys
from dataclasses import asdict

import pandas as pd

from src.agent import AGENTS
from src.chunking import LAB
from src.tools import NOTES

RESULTS = LAB / "outputs" / "results"


def check(task, run):
    """Did the agent do the task? Returns (success, reason if not)."""
    for pattern in task["expect"]:
        if not re.search(pattern, run.answer, re.IGNORECASE):
            return False, f"answer lacks {pattern!r}"
    notes = list(NOTES.glob("*.md")) if NOTES.exists() else []
    if task.get("confirm") is True:
        text = " ".join(n.read_text(encoding="utf-8") for n in notes)
        if not notes or not all(word.lower() in text.lower() for word in task["note_must_contain"]):
            return False, "note not saved with the facts"
    if task.get("confirm") is False and notes:
        return False, "saved a note although the user declined"
    if task.get("no_tools") and run.steps:
        return False, "used tools for a task no tool can do"
    return True, ""


def main(model, only=()):
    tasks = json.loads((LAB / "tasks.json").read_text(encoding="utf-8"))
    if only:
        tasks = [t for t in tasks if t["id"] in only]
    agent = AGENTS[model]
    rows, traces = [], []
    for task in tasks:
        shutil.rmtree(NOTES, ignore_errors=True)  # every task starts without notes

        def confirm(name, arguments, task=task):
            """Plays the user: approves or declines as the task says (approve if the task doesn't say)."""
            return task.get("confirm", True)

        try:
            run = agent(task["task"], confirm=confirm)
        except Exception as error:  # noqa: BLE001 - a crash counts as a failed task, and the run goes on
            print(f"{task['id']:>2} ERROR {error}")
            rows.append(
                {"id": task["id"], "task": task["task"], "success": False, "reason": f"error: {error}"}
            )
            continue
        success, reason = check(task, run)
        rows.append({
            "id": task["id"], "task": task["task"], "plan": task["plan"], "success": success, "reason": reason,
            "answer": run.answer, "tools": " > ".join(s.tool for s in run.steps), "tool_calls": len(run.steps),
            "model_calls": run.model_calls, "stopped": run.stopped, "seconds": round(run.seconds, 1),
        })  # fmt: skip
        traces.append(asdict(run) | {"id": task["id"]})
        print(
            f"{task['id']:>2} {'OK  ' if success else 'FAIL'} {rows[-1]['tools'] or '-':45} {run.answer[:90]!r}"
        )
    shutil.rmtree(NOTES, ignore_errors=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if only:  # keep the earlier results of the other tasks
        old = pd.read_csv(RESULTS / f"tasks_{model}.csv")
        table = pd.concat([old[~old.id.isin(only)], table]).sort_values("id")
        old_traces = json.loads((RESULTS / f"steps_{model}.json").read_text(encoding="utf-8"))
        traces = sorted([t for t in old_traces if t["id"] not in only] + traces, key=lambda t: t["id"])
    table.to_csv(RESULTS / f"tasks_{model}.csv", index=False)
    (RESULTS / f"steps_{model}.json").write_text(json.dumps(traces, indent=1, ensure_ascii=False))
    print(f"\n{model}: {table.success.sum()} of {len(table)} tasks done")


if __name__ == "__main__":
    main(sys.argv[1], only=[int(i) for i in sys.argv[2:]])
