import json
import re

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.api import routes
from app.core.config import settings
from app.llm import LLMUnavailableError
from app.rag.ingest import build_document
from app.storage import DocStore, LocalBackend

TEXT = """Introduction

The Lighthouse Keepers' Handbook explains how coastal lighthouses were run. It covers the lamp, the logbook and the daily routine of a keeper.

Section 1. The Lamp

The lamp burned whale oil until 1860, when kerosene replaced it because it was cheaper and brighter. Keepers trimmed the wicks every four hours during the night. A dirty lens could cut the light's range by half.

Section 2. The Logbook

Every keeper wrote the weather, passing ships and any repairs in the logbook at sunrise and sunset. Inspectors read the logbook twice a year and could fine a keeper for missing entries.

Section 3. Daily Routine

The keeper painted the tower every spring. Supplies arrived by boat once a month, weather permitting. In winter storms the keeper might stay awake for two days to keep the light burning.
"""


class FakeLLM:
    """Canned replies keyed on the system prompt, so every LLM-using path can be tested."""

    def __init__(self) -> None:
        self.calls = 0
        self.roles: list[str] = []

    def available(self) -> bool:
        return True

    def complete(self, system, user, trace, max_tokens=700, role="utility"):  # noqa: ANN001, ANN201, ARG002
        self.roles.append(role)
        self.calls += 1
        trace.llm_calls += 1
        trace.llm_tokens += 100
        s = system.lower()
        ids = re.findall(r"<(\d+)>", user)
        if "test set" in s:
            return json.dumps(
                [
                    {
                        "question": "When did kerosene replace whale oil?",
                        "answer": "In 1860.",
                        "quote": "The lamp burned whale oil until 1860",
                    },
                    {
                        "question": "How often was the logbook read?",
                        "answer": "Twice a year.",
                        "quote": "Inspectors read the logbook twice a year",
                    },
                    {
                        "question": "How did supplies arrive?",
                        "answer": "By boat monthly.",
                        "quote": "Supplies arrived by boat once a month",
                    },
                    {
                        "question": "A made-up one",
                        "answer": "x",
                        "quote": "this sentence is not in the document at all",
                    },
                ]
            )
        if "index document passages" in s:
            return json.dumps({i: [f"what about passage {i}?", f"why passage {i}?"] for i in ids})
        if "summarise each" in s:
            return json.dumps({i: f"what about passage {i}?" for i in ids})
        if "hypothetical" in s or "three different short passages" in s:
            return '["Kerosene replaced whale oil in 1860.", "The lamp fuel changed."]'
        if "structured search" in s:
            return '{"query": "logbook entries", "section": "The Logbook", "page_min": null, "page_max": null}'
        if "gathering evidence" in s:
            return (
                '{"enough": false, "next_query": "inspectors fine keepers"}'
                if "Previous search: When" in user or "Previous search: How" in user
                else '{"enough": true}'
            )
        if "rewrite the question" in s:
            return "lamp fuel kerosene"
        if "by using tools" in s:
            if "Observation" not in user:
                return '{"thought": "search it", "tool": "search", "input": "kerosene lamp"}'
            found = re.findall(r"<(\d+)>", user)
            return json.dumps({"thought": "done", "tool": "finish", "input": [int(found[0])]})
        if "grade a question-answering" in s:
            return '{"faithfulness": 1, "relevance": 0.5, "correctness": 1, "reason": "ok"}'
        return "Kerosene replaced whale oil in 1860 [1]."


class DeadLLM:
    def available(self) -> bool:
        return False

    def complete(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201, ARG002
        raise LLMUnavailableError("no key")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No test reaches Groq or AWS; uploads go to a temp folder."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    llm.api_key.cache_clear()
    monkeypatch.setattr(settings, "GROQ_API_KEY_PARAMETER", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    monkeypatch.setattr(settings, "MIN_CHARS", 200)
    monkeypatch.setattr("app.storage._store", DocStore(LocalBackend(tmp_path / "store")))
    llm.llm_cap.reset()
    routes.upload_cap.reset()
    routes.corpora.items.clear()
    yield
    llm.api_key.cache_clear()


@pytest.fixture
def doc():
    return build_document("handbook.md", [TEXT], markdown=False)


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(routes, "get_llm", lambda: fake)
    return fake


@pytest.fixture
def client() -> TestClient:
    from app.main import _hits, app

    _hits.clear()
    return TestClient(app)
