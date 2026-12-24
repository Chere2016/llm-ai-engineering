"""Quick checks with a fake model: no network, no GPU, no API key."""

import json

import pytest
from pydantic import ValidationError

import src.extract as extract_module
from src.extract import messages_for, parse
from src.llm import API, LOCAL, Reply


def test_parse_accepts_json_inside_code_fences():
    info = parse('Sure!\n```json\n{"sentiment": "negative", "product": "lamp", "complaint": null}\n```')
    assert info.sentiment == "negative" and info.product == "lamp" and info.complaint is None


@pytest.mark.parametrize(
    "bad",
    [
        '{"sentiment": "mixed", "product": "lamp", "complaint": null}',  # not one of the two allowed values
        '{"sentiment": "positive", "product": "", "complaint": null}',  # empty product
        '{"sentiment": "positive", "product": "lamp", "complaint": null, "stars": 5}',  # extra field
        '{"sentiment": "positive", "product": "lamp"}',  # missing complaint
    ],
)
def test_schema_rejects_wrong_answers(bad):
    with pytest.raises(ValidationError):
        parse(bad)


def test_parse_rejects_text_without_json():
    with pytest.raises(json.JSONDecodeError):
        parse("The review is positive.")


def test_few_shot_puts_two_examples_before_the_review():
    assert len(messages_for("my review", "zero-shot")) == 1
    few = messages_for("my review", "few-shot")
    assert [m["role"] for m in few] == ["user", "assistant", "user", "assistant", "user"]
    assert few[-1]["content"] == "my review"


def test_extract_retries_with_the_error_and_then_succeeds(monkeypatch):
    answers = iter(["not json at all", '{"sentiment": "positive", "product": "mug", "complaint": null}'])
    seen = []

    def fake_chat(model, messages, **options):
        seen.append(messages)
        return Reply(model, next(answers), 100, 20, 0.1)

    monkeypatch.setattr(extract_module, "chat", fake_chat)
    result = extract_module.extract(LOCAL, "review text")
    assert result.attempts == 2 and result.info.product == "mug"
    # the second request contains the bad answer and the error message
    assert seen[1][-2] == {"role": "assistant", "content": "not json at all"}
    assert "not valid" in seen[1][-1]["content"]


def test_cost_uses_the_price_per_million_tokens():
    assert Reply(API, "", 1_000_000, 0, 1.0).cost == pytest.approx(0.25)
    assert Reply(API, "", 0, 1_000_000, 1.0).cost == pytest.approx(1.50)
    assert Reply(LOCAL, "", 5_000, 5_000, 1.0).cost == 0


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


def test_retries_server_errors_but_not_bad_requests(monkeypatch):
    from src import llm

    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)  # don't really wait in a test
    calls = iter([ApiError(504), ApiError(429), "answer"])

    def flaky():
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    assert llm._with_retries(flaky) == ("answer", 2)

    def bad_request():
        raise ApiError(400)

    with pytest.raises(ApiError):
        llm._with_retries(bad_request)
