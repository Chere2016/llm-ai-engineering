"""Tests for the tools, the guardrails, the agent loop and the MCP server.

A scripted fake model replaces Ollama, and rag_search is replaced by a fake: no GPU, network or key needed.
"""

import asyncio
import json

import pytest
from mcp import Client

from src import agent, tools
from src.chunking import LAB
from src.evaluate import check
from src.mcp_server import server

# ---- calculator: exact and safe ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "result"),
    [
        ("540 / 175", "3.085714"),
        ("0.175 * 2,400 + 12 ** 2", "564.0"),
        ("sqrt(16) - 2^3", "-4.0"),
        ("-(3)", "-3"),
    ],
)
def test_calculator_works_out_arithmetic(expression, result):
    assert tools.calculator(expression) == result


@pytest.mark.parametrize(
    "attack", ["__import__('os').system('ls')", "open('x').read()", "10 ** 10000000", "x + 1"]
)
def test_calculator_refuses_anything_but_arithmetic(attack):
    with pytest.raises(ValueError):
        tools.calculator(attack)


# ---- input checks ------------------------------------------------------------------------------


def test_bad_arguments_become_an_error_message_not_a_crash():
    assert tools.run_tool("calculator", {"expr": "1+1"}).startswith("Error: ValidationError")  # wrong field
    assert tools.run_tool("calculator", {"expression": "1" * 300}).startswith("Error")  # too long
    assert tools.run_tool("send_email", {}).startswith("Error: there is no tool")


def test_long_results_are_cut(monkeypatch):
    monkeypatch.setattr(tools.TOOLS["rag_search"], "function", lambda query: "x" * 9000)
    monkeypatch.setattr(tools.TOOLS["wikipedia_search"], "function", lambda query: "x" * 9000)
    assert len(tools.run_tool("rag_search", {"query": "anything"})) < 7100  # three whole passages allowed
    assert len(tools.run_tool("wikipedia_search", {"query": "anything"})) < 2600  # the default limit


def test_task_check():
    assert agent.check_task("   ") and agent.check_task("x" * 2000)
    assert agent.check_task("What is 2 + 2?") is None


# ---- the agent loop, with a scripted model -------------------------------------------------------


def scripted(*turns):
    """A fake ollama.chat that plays the given turns in order. A turn is a list of tool calls or a final text."""
    turns = list(turns)

    def chat(**_):
        turn = turns.pop(0)
        if isinstance(turn, str):
            return {"message": {"role": "assistant", "content": turn}}
        calls = [{"function": {"name": name, "arguments": args}} for name, args in turn]
        return {"message": {"role": "assistant", "content": "", "tool_calls": calls}}

    return chat


def test_loop_runs_tools_and_returns_the_final_answer(monkeypatch):
    monkeypatch.setattr(
        agent.ollama, "chat", scripted([("calculator", {"expression": "540/175"})], "About 3.09.")
    )
    run = agent.run_local("How many times larger?", confirm=lambda *_: True)
    assert run.answer == "About 3.09." and run.stopped == "answered"
    assert [(s.tool, s.result) for s in run.steps] == [("calculator", "3.085714")]
    assert run.model_calls == 2


def test_declined_action_is_not_run(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "NOTES", tmp_path / "notes")
    monkeypatch.setattr(
        agent.ollama, "chat", scripted([("save_note", {"title": "T", "text": "x"})], "Not saved.")
    )
    run = agent.run_local("Save a note", confirm=lambda *_: False)
    assert run.confirmations == [("save_note", False)]
    assert not (tmp_path / "notes").exists()  # nothing was written
    assert "declined" in run.steps[0].result


def test_approved_action_is_run(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "NOTES", tmp_path / "notes")
    monkeypatch.setattr(
        agent.ollama, "chat", scripted([("save_note", {"title": "Q Learning", "text": "x"})], "Saved.")
    )
    run = agent.run_local("Save a note", confirm=lambda *_: True)
    assert run.confirmations == [("save_note", True)]
    assert (tmp_path / "notes" / "q-learning.md").exists()


def test_step_limit_stops_an_endless_agent(monkeypatch):
    turns = [[("calculator", {"expression": f"{i}+1"})] for i in range(10)]
    monkeypatch.setattr(agent.ollama, "chat", scripted(*turns))
    run = agent.run_local("Loop forever", max_steps=3, confirm=lambda *_: True)
    assert run.stopped == "step limit" and run.model_calls == 3


def test_repeating_the_same_call_stops_the_agent(monkeypatch):
    same = [("calculator", {"expression": "1+1"})]
    monkeypatch.setattr(agent.ollama, "chat", scripted(same, same, same, "never reached"))
    run = agent.run_local("Repeat", confirm=lambda *_: True)
    assert run.stopped == "repeated call" and len(run.steps) == 2


# ---- the task checker --------------------------------------------------------------------------


def test_checker_needs_every_expected_fact():
    task = {"expect": ["google", "1998"]}
    assert check(task, agent.Run("t", "m", answer="Google, founded in 1998."))[0]
    assert not check(task, agent.Run("t", "m", answer="Google."))[0]


def test_tasks_file():
    tasks = json.loads((LAB / "tasks.json").read_text(encoding="utf-8"))
    assert len(tasks) == 20 and len({t["id"] for t in tasks}) == 20


# ---- the MCP server, through a real MCP client (in the same process) ------------------------------


def test_mcp_server_lists_and_runs_tools(monkeypatch):
    monkeypatch.setattr(
        tools.TOOLS["rag_search"], "function", lambda query: f"[Dropout] passage about {query}"
    )

    async def talk():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            calc = await client.call_tool("calculate", {"expression": "2 * 21"})
            search = await client.call_tool("search_ml_articles", {"query": "dropout patent"})
            return names, calc.content[0].text, search.content[0].text

    names, calc, search = asyncio.run(talk())
    assert names == {"search_ml_articles", "calculate"}  # save_note is not offered over MCP
    assert calc == "42" and "dropout patent" in search


def test_wikipedia_retries_after_a_rate_limit(monkeypatch):
    """A 429 answer is retried after the wait the server asks for; the second try succeeds."""
    import io
    import urllib.error

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None
            )
        return io.BytesIO(
            b'{"query": {"pages": [{"index": 1, "title": "Helsinki", "extract": "Capital of Finland."}]}}'
        )

    monkeypatch.setattr(tools.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(tools.time, "sleep", lambda seconds: None)
    assert tools.wikipedia_search("capital of Finland") == "[Helsinki] Capital of Finland."
    assert len(calls) == 2
