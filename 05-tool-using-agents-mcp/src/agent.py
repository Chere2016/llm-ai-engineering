"""The agent loop, written by hand: ask the model, run the tools it asks for, send back the results, repeat.

    task -> model -> asks for tool(s)? -- yes --> check + run them -> results go back to the model -> repeat
                                       -- no  --> that text is the final answer

Guardrails: a limit on steps, a check of the task and of every tool's arguments, a stop when the model
repeats the same call, and the user's confirmation before any tool that changes data.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field

import ollama
from google import genai
from google.genai import types

from src.tools import TOOLS, run_tool

LOCAL = "qwen3:4b-instruct"
GEMINI = "gemini-3.1-flash-lite"
MAX_STEPS = 8  # model calls per task; a stuck agent stops here instead of looping (and spending) forever
MAX_TASK_CHARS = 1000

SYSTEM = """You are a careful research assistant with tools.
- For facts about machine learning and AI, use rag_search first. For other facts (people, places, companies), use wikipedia_search.
- Never guess a fact or a number: look it up. Use the calculator for every calculation, even simple ones.
- You can call several tools one after another. When you have everything, reply with a short final answer
  (one or two sentences) that states the result and where it came from.
- If no tool can do what the user asks, say so plainly instead of pretending."""


@dataclass
class Step:
    """One tool call made by the agent."""

    tool: str
    arguments: dict
    result: str


@dataclass
class Run:
    """Everything that happened while the agent worked on one task."""

    task: str
    model: str
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    model_calls: int = 0
    stopped: str = "answered"  # answered, step limit, repeated call, rejected task, or error
    confirmations: list[tuple[str, bool]] = field(default_factory=list)  # (tool, approved?)
    seconds: float = 0.0


def check_task(task):
    """Input check on the user's request before the agent starts. Returns a reason to refuse, or None."""
    if not task.strip():
        return "The task is empty."
    if len(task) > MAX_TASK_CHARS:
        return f"The task is longer than {MAX_TASK_CHARS} characters."
    return None


def execute(run, name, arguments, confirm):
    """Run one requested tool, after asking the user if the tool changes data."""
    tool = TOOLS.get(name)
    if tool is not None and tool.changes_data:
        approved = confirm(name, arguments)
        run.confirmations.append((name, approved))
        if not approved:
            result = "The user declined this action. Nothing was changed. Do not try again; tell the user."
            run.steps.append(Step(name, arguments, result))
            return result
    result = run_tool(name, arguments)
    run.steps.append(Step(name, arguments, result))
    return result


def repeated(run, name, arguments):
    """True if the agent already made this exact call twice: it is going round in circles."""
    same = [s for s in run.steps if s.tool == name and s.arguments == arguments]
    return len(same) >= 2


def ask_user(name, arguments):
    """The default confirmation: ask in the terminal."""
    reply = input(f"The agent wants to run {name} with {json.dumps(arguments)}. Allow? [y/N] ")
    return reply.strip().lower() == "y"


# ---- local model (Ollama) ----------------------------------------------------------------------


def run_local(task, max_steps=MAX_STEPS, confirm=ask_user):
    """The loop with the local model. Ollama uses the OpenAI-style message format."""
    run = Run(task, LOCAL)
    started = time.perf_counter()
    if reason := check_task(task):
        run.answer, run.stopped = f"Refused: {reason}", "rejected task"
        return run
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    tools = [{"type": "function", "function": t.schema()} for t in TOOLS.values()]
    for _ in range(max_steps):
        reply = ollama.chat(
            model=LOCAL, messages=messages, tools=tools, options={"temperature": 0, "num_ctx": 8192}
        )
        run.model_calls += 1
        message = reply["message"]
        messages.append(message)  # the model's turn, including its tool requests
        if not message.get("tool_calls"):  # no tool requested: this is the final answer
            run.answer = message.get("content", "").strip()
            break
        for call in message["tool_calls"]:
            name, arguments = call["function"]["name"], dict(call["function"]["arguments"])
            if repeated(run, name, arguments):
                run.stopped = "repeated call"
                break
            result = execute(run, name, arguments, confirm)
            messages.append({"role": "tool", "content": result, "tool_name": name})
        if run.stopped == "repeated call":
            break
    else:
        run.stopped = "step limit"
    run.seconds = time.perf_counter() - started
    return run


# ---- API model (Gemini) ------------------------------------------------------------------------

_client = None
_last_call = 0.0
GAP_SECONDS = float(os.environ.get("GEMINI_MIN_GAP_SECONDS", "4.2"))  # free tier: 15 calls a minute


def _gemini_call(contents, config, tries=6):
    """One Gemini request, paced for the free tier, retrying rate limits, server errors and timeouts."""
    global _client, _last_call
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 30_000})
    for attempt in range(tries):
        time.sleep(max(0.0, _last_call + GAP_SECONDS - time.monotonic()))
        _last_call = time.monotonic()
        try:
            return _client.models.generate_content(model=GEMINI, contents=contents, config=config)
        except Exception as error:  # only temporary errors are retried
            temporary = (
                getattr(error, "code", None) in {429, 500, 503, 504} or "time" in type(error).__name__.lower()
            )
            if not temporary or attempt == tries - 1:
                raise
            hint = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
            time.sleep(float(hint.group(1)) + 1 if hint else 2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def run_gemini(task, max_steps=MAX_STEPS, confirm=ask_user):
    """The same loop with Gemini's function calling. Its format differs, the idea is the same."""
    run = Run(task, GEMINI)
    started = time.perf_counter()
    if reason := check_task(task):
        run.answer, run.stopped = f"Refused: {reason}", "rejected task"
        return run
    declarations = [
        types.FunctionDeclaration(
            name=t.name, description=t.description, parameters_json_schema=t.schema()["parameters"]
        )
        for t in TOOLS.values()
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0,
        tools=[types.Tool(function_declarations=declarations)],
        # we run the tools ourselves: the SDK must not call Python functions on its own
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]
    for _ in range(max_steps):
        reply = _gemini_call(contents, config)
        run.model_calls += 1
        calls = reply.function_calls or []
        if not calls:
            run.answer = (reply.text or "").strip()
            break
        contents.append(reply.candidates[0].content)  # the model's turn, including its tool requests
        parts = []
        for call in calls:
            arguments = dict(call.args or {})
            if repeated(run, call.name, arguments):
                run.stopped = "repeated call"
                break
            result = execute(run, call.name, arguments, confirm)
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        if run.stopped == "repeated call":
            break
        contents.append(types.Content(role="user", parts=parts))  # all tool results in one turn
    else:
        run.stopped = "step limit"
    run.seconds = time.perf_counter() - started
    return run


AGENTS = {"local": run_local, "gemini": run_gemini}
