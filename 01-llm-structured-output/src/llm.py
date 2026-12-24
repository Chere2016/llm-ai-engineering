"""One small interface to two LLMs: Qwen3 4B on this computer (Ollama) and Gemini 3.1 Flash-Lite (Google API).

    reply = chat("qwen3:4b-instruct", [{"role": "user", "content": "Hi"}], system="Be brief.")
    reply.text, reply.input_tokens, reply.output_tokens, reply.seconds, reply.cost

Every call is measured the same way, so the two models can be compared fairly.
"""

import os
import re
import time
from dataclasses import dataclass

import ollama

LOCAL = "qwen3:4b-instruct"
API = "gemini-3.1-flash-lite"
# US dollars per 1 million tokens (input, output), Gemini API paid tier, read on 2026-12-24 from
# https://ai.google.dev/gemini-api/docs/pricing. A local model costs nothing per call (you pay for the computer).
PRICES = {API: (0.25, 1.50), LOCAL: (0.0, 0.0)}
TIMEOUT_SECONDS = 15  # normal Gemini answers here take 0.3 to 6 seconds
# the free tier of the Gemini API allows 15 requests per minute for this model: one every 4 seconds at most
GEMINI_MIN_GAP_SECONDS = float(os.environ.get("GEMINI_MIN_GAP_SECONDS", "4.2"))
_last_gemini_call = 0.0


def _wait_for_rate_limit():
    """Sleep just long enough to keep Gemini calls at least GEMINI_MIN_GAP_SECONDS apart."""
    global _last_gemini_call
    wait = _last_gemini_call + GEMINI_MIN_GAP_SECONDS - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_gemini_call = time.monotonic()


@dataclass
class Reply:
    """What one call returned, and what it cost."""

    model: str
    text: str
    input_tokens: int  # tokens in the prompt (system + messages)
    output_tokens: int  # tokens the model wrote
    seconds: float  # wall-clock time of the whole call
    first_token_seconds: float | None = None  # streaming only: how long until the first piece arrived
    network_retries: int = 0  # API calls that failed (server error or timeout) and were sent again

    @property
    def cost(self):
        """Price of this call in US dollars."""
        per_input, per_output = PRICES[self.model]
        return (self.input_tokens * per_input + self.output_tokens * per_output) / 1_000_000


def _gemini():
    """The Gemini client, created once. It reads the key from the GEMINI_API_KEY environment variable."""
    from google import genai  # imported here so the local model works without the Google package loaded

    if not hasattr(_gemini, "client"):
        # without a timeout, one stuck request can block the program forever (it happened: see the README)
        _gemini.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": TIMEOUT_SECONDS * 1000}
        )
    return _gemini.client


def _gemini_config(system, temperature, json_schema):
    from google.genai import types

    return types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        # Flash-Lite can "think" before answering; those hidden tokens cost money and time, and this task
        # doesn't need them, so the thinking budget is 0
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        # with a schema, the API only allows output that matches it (constrained decoding)
        response_mime_type="application/json" if json_schema else None,
        response_json_schema=json_schema,
    )


def _gemini_contents(messages):
    """Gemini calls the assistant role "model" and wants the text inside "parts"."""
    return [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
    ]


def _with_retries(call, tries=5, before_retry=None):
    """Run call() and return (its result, how many times it had to be retried).

    Retried: 429 (too many requests), 500/503 (server trouble), 504 and timeouts (server too slow).
    Between tries we wait 1, 2, 4, 8 seconds ("exponential backoff"). Other errors, like a wrong argument
    (400) or a bad key (401/403), would fail again, so they are raised at once.
    """
    for attempt in range(tries):
        try:
            return call(), attempt
        except Exception as error:  # the SDKs raise their own error types; we look at the status code
            status = getattr(error, "code", None) or getattr(error, "status_code", None)
            timed_out = "Timeout" in type(error).__name__  # httpx.ReadTimeout, ConnectTimeout, ...
            if (status not in (429, 500, 503, 504) and not timed_out) or attempt == tries - 1:
                raise
            # a 429 says how long to wait ("Please retry in 49.9s"); otherwise wait 1, 2, 4, 8 seconds
            asked = re.search(r"retry in ([\d.]+)s", str(error))
            time.sleep(float(asked.group(1)) + 1 if asked else 2**attempt)
            if before_retry:
                before_retry()  # e.g. keep the retry under the rate limit too


def chat(model, messages, system=None, temperature=0.0, json_schema=None):
    """Send messages, wait for the whole answer. json_schema (a dict) forces JSON that matches it."""
    if model.startswith("gemini"):
        _wait_for_rate_limit()  # before the clock starts: our own pause is not the model's speed
    start = time.perf_counter()
    if model.startswith("gemini"):

        def one_call():
            return _gemini().models.generate_content(
                model=model,
                contents=_gemini_contents(messages),
                config=_gemini_config(system, temperature, json_schema),
            )

        response, retries = _with_retries(one_call, before_retry=_wait_for_rate_limit)
        usage = response.usage_metadata
        return Reply(
            model,
            response.text or "",
            usage.prompt_token_count or 0,
            (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            time.perf_counter() - start,
            network_retries=retries,
        )
    full = ([{"role": "system", "content": system}] if system else []) + list(messages)
    response = ollama.chat(
        model=model,
        messages=full,
        format=json_schema,  # Ollama also supports constrained decoding with a JSON schema
        options={"temperature": temperature, "num_ctx": 4096},
        keep_alive="10m",  # keep the model in GPU memory between calls
    )
    return Reply(
        model,
        response.message.content,
        response.prompt_eval_count,
        response.eval_count,
        time.perf_counter() - start,
    )


def stream(model, messages, system=None, temperature=0.0):
    """Yield the answer piece by piece as the model writes it; the last item is the Reply with the counts."""
    if model.startswith("gemini"):
        _wait_for_rate_limit()
    start, first, pieces, retries = time.perf_counter(), None, [], 0
    if model.startswith("gemini"):
        usage = None
        while True:
            try:
                for chunk in _gemini().models.generate_content_stream(
                    model=model,
                    contents=_gemini_contents(messages),
                    config=_gemini_config(system, temperature, None),
                ):
                    if chunk.text:
                        first = first or time.perf_counter() - start
                        pieces.append(chunk.text)
                        yield chunk.text
                    usage = chunk.usage_metadata or usage  # the totals arrive with the last chunks
                break
            except Exception as error:
                # start again only if nothing was shown yet: otherwise the reader would see text twice
                timed_out = "Timeout" in type(error).__name__ or getattr(error, "code", None) == 504
                if pieces or not timed_out or retries == 4:
                    raise
                retries += 1
                time.sleep(2 ** (retries - 1))
                _wait_for_rate_limit()
        counts = (usage.prompt_token_count or 0, usage.candidates_token_count or 0)
    else:
        full = ([{"role": "system", "content": system}] if system else []) + list(messages)
        for chunk in ollama.chat(
            model=model, messages=full, stream=True, options={"temperature": temperature}, keep_alive="10m"
        ):
            if chunk.message.content:
                first = first or time.perf_counter() - start
                pieces.append(chunk.message.content)
                yield chunk.message.content
            if chunk.done:  # the last chunk carries the token counts
                counts = (chunk.prompt_eval_count, chunk.eval_count)
    yield Reply(model, "".join(pieces), *counts, time.perf_counter() - start, first, network_retries=retries)
