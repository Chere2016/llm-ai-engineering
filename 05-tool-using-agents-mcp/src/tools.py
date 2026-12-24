"""The tools the agent can use. Each tool is a normal Python function plus a description for the model.

The model never runs code itself. It only *asks* for a tool by name with arguments (JSON);
our agent loop checks the request, runs the function, and sends the result back.
"""

import ast
import json
import math
import operator
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from pydantic import BaseModel, Field

from src.chunking import LAB

NOTES = LAB / "data" / "notes"  # where save_note writes (not in git)
MAX_RESULT_CHARS = 2500  # a tool result longer than this is cut, so one result can't fill the model's memory


# ---- argument schemas: the model must send exactly these fields -------------------------------


class CalculatorArgs(BaseModel):
    expression: str = Field(
        max_length=200, description="An arithmetic expression, e.g. '(540 / 175) * 2' or 'sqrt(2) ** 3'."
    )


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=200, description="What to look for, in a few words.")


class NoteArgs(BaseModel):
    title: str = Field(min_length=1, max_length=80, description="A short title for the note.")
    text: str = Field(min_length=1, max_length=2000, description="The content of the note.")


# ---- 1. calculator: safe arithmetic, never Python's eval -------------------------------------

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip
FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "abs": abs, "round": round}


def calculator(expression):
    """Work out an arithmetic expression. Only numbers, + - * / // % **, brackets and a few functions.

    eval() would run any Python code the model writes (for example deleting files), so instead we read
    the expression as a syntax tree and allow only the safe parts.
    """

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            if isinstance(node.op, ast.Pow) and abs(value(node.right)) > 100:
                raise ValueError("exponent too large")  # 10 ** 10000000 would freeze the computer
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
            return FUNCTIONS[node.func.id](*[value(a) for a in node.args])
        raise ValueError(f"not allowed in a calculation: {ast.unparse(node)}")

    expression = expression.replace(",", "").replace("^", "**")  # "5,000" -> 5000; "2^3" -> 2**3
    result = value(ast.parse(expression, mode="eval").body)
    return str(round(result, 6))


# ---- 2. Wikipedia search: live, for facts outside our 50 articles ----------------------------

_last_wikipedia_call = 0.0


def wikipedia_search(query):
    """Search English Wikipedia and return the opening paragraph of the best 2 matching articles."""
    global _last_wikipedia_call
    time.sleep(max(0.0, _last_wikipedia_call + 1.0 - time.monotonic()))  # at most one request a second
    _last_wikipedia_call = time.monotonic()
    params = {
        "action": "query", "format": "json", "formatversion": "2", "generator": "search",
        "gsrsearch": query, "gsrlimit": "2", "prop": "extracts", "exintro": "1",
        "explaintext": "1", "exsentences": "6",
    }  # fmt: skip
    request = urllib.request.Request(
        "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "agent-lab/1.0 (educational project)"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=20) as answer:
                pages = json.load(answer).get("query", {}).get("pages", [])
            break
        except urllib.error.HTTPError as error:
            # 429 = too many requests: wait as long as the server asks (or 2, 4, 8 s), then try again
            if error.code != 429 or attempt == 3:
                raise
            hint = error.headers.get("Retry-After", "")
            time.sleep(min(30.0, float(hint) if hint.isdigit() else 2 ** (attempt + 1)))
    pages.sort(key=lambda page: page.get("index", 99))  # Wikipedia's own ranking
    if not pages:
        return "No Wikipedia article found."
    return "\n\n".join(f"[{p['title']}] {p.get('extract', '').strip()}" for p in pages)


# ---- 3. search in our own 50 articles (the RAG search from the earlier labs) -------------------

_retriever = None


def rag_search(query):
    """Search the 50 machine learning articles with hybrid search and the reranker; return the best 3 passages."""
    global _retriever
    if _retriever is None:
        from src.retrieval import Retriever  # loaded only when first needed: it takes about 10 seconds

        _retriever = Retriever(reranker="bge")
    results = _retriever.search(query, mode="hybrid+rerank", k=3)
    # whole passages (about 2,200 characters each): the answer can be anywhere in a passage
    return "\n\n".join(f"[{chunk.article}] {chunk.text}" for chunk, _ in results)


def close():
    """Close the search index if it was opened (only one program may open it at a time)."""
    if _retriever is not None:
        _retriever.client.close()


# ---- 4. save a note: the one tool that changes something, so it needs the user's OK ------------


def save_note(title, text):
    """Save a note as a Markdown file in data/notes/."""
    NOTES.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "note"  # a safe file name
    path = NOTES / f"{name}.md"
    path.write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
    return f"Saved the note as {path.name}."


# ---- the registry the agent loop uses ----------------------------------------------------------


@dataclass
class Tool:
    name: str
    description: str
    function: object
    args: type[BaseModel]
    changes_data: bool = False  # True = ask the user before running it
    max_chars: int = MAX_RESULT_CHARS  # longer results are cut

    def schema(self):
        """The tool as JSON schema, the format both Ollama and Gemini expect."""
        parameters = self.args.model_json_schema()
        parameters.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": parameters}


TOOLS = {
    tool.name: tool
    for tool in [
        Tool(
            "calculator", "Do arithmetic exactly. Use it for every calculation.", calculator, CalculatorArgs
        ),
        Tool(
            "rag_search",
            "Search 50 Wikipedia articles about machine learning, AI and their history. Try this first for ML topics.",
            rag_search,
            SearchArgs,
            max_chars=7000,  # three whole passages
        ),
        Tool(
            "wikipedia_search",
            "Search all of English Wikipedia: people, places, companies, dates. Use it for facts outside machine learning.",
            wikipedia_search,
            SearchArgs,
        ),
        Tool(
            "save_note",
            "Save a note for the user. Changes data, so the user must confirm.",
            save_note,
            NoteArgs,
            changes_data=True,
        ),
    ]
}


def run_tool(name, arguments):
    """Check the arguments, run the tool, and return its result as text (errors too, so the model can react)."""
    if name not in TOOLS:
        return f"Error: there is no tool called {name!r}. Available: {', '.join(TOOLS)}."
    tool = TOOLS[name]
    try:
        checked = tool.args.model_validate(arguments)  # input check: right fields, types and lengths
        result = str(tool.function(**checked.model_dump()))
    except Exception as error:  # noqa: BLE001 - any failure becomes a message for the model, not a crash
        return f"Error: {type(error).__name__}: {str(error)[:300]}"
    if len(result) > tool.max_chars:
        result = result[: tool.max_chars] + " ...(cut)"
    return result
