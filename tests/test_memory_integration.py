import json
import secrets
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

NAME = "2025-11-04-dinner.md"
QUESTION = "Τι είχαμε πει για το οικογενειακό δείπνο;"


@contextmanager
def lab_client(tmp_path, monkeypatch, enabled=True):
    root = tmp_path / "Knowledge"
    folder = root / "EvenRealities" / "Conversations"
    folder.mkdir(parents=True)
    (folder / NAME).write_text(
        "# Transcript\n\nThe family dinner was postponed until Saturday."
    )
    (root / "contact.md").write_text("Personal contact number withheld")
    acl = tmp_path / "policy"
    acl.mkdir(mode=0o700)
    grant = acl / "access.json"
    grant.write_text(json.dumps([["tester", "glasses", "lab", "conversations"]]))
    grant.chmod(0o600)
    password = secrets.token_urlsafe(24)
    static = secrets.token_urlsafe(24)
    for key, val in {
        "KNOWLEDGE_PATH": str(root),
        "DATABASE_PATH": str(tmp_path / "scratch.db"),
        "AUTH_USERNAME": "tester",
        "AUTH_PASSWORD": password,
        "AUTH_STATIC_TOKEN": static,
        "SEMANTIC_MEMORY_ENABLED": str(enabled),
        "SEMANTIC_ACCESS_DIR": str(acl),
        "WEB_SEARCH_ENABLED": "false",
    }.items():
        monkeypatch.setenv(key, val)
    get_settings.cache_clear()
    try:
        with TestClient(app) as c:
            login = c.post(
                "/v1/auth/signin",
                json={"username": "tester", "password": password},
            ).json()
            c.auth_scheme = login["token_type"]
            yield c, login["access_token"], grant
    finally:
        get_settings.cache_clear()


def socket(c, t, s="lab"):
    return c.websocket_connect(
        "/v1/ws?client_id=glasses&session_id=" + s,
        headers={"Authorization": f"{c.auth_scheme} {t}"},
    )


def test_scoped_recall(tmp_path, monkeypatch):
    from app import semantic

    async def local(texts):
        assert all("contact number" not in t for t in texts)
        return [[1.0, 0.0] for t in texts]

    monkeypatch.setattr(semantic, "local_batch", local)
    with lab_client(tmp_path, monkeypatch) as (c, t, grant), socket(c, t) as ws:
        assert ws.receive_json().get("semantic_memory") is True
        ws.send_json(
            {
                "type": "transcript",
                "event_id": "request",
                "text": QUESTION,
                "is_final": True,
            }
        )
        ack = ws.receive_json()
        assert ack["reason"] == "historical_match"
        card = ws.receive_json()
        assert card["type"] == "insight" and card["event_id"] == "request"
        assert (
            card["memory_source"] == NAME
            and "2025-11-04" in card["text"]
            and "Saturday" in card["text"]
        )
        ws.send_json(
            {
                "type": "insight_receipt",
                "insight_id": card["insight_id"],
                "status": "displayed",
            }
        )
        assert ws.receive_json()["type"] == "insight_receipt_saved"
        grant.write_text("[]")
        ws.send_json({"type": "transcript", "event_id": "next", "text": QUESTION})
        assert ws.receive_json()["reason"] == "memory_unavailable"


def ask(ws, text):
    ws.send_json({"type": "transcript", "event_id": "test", "text": text})
    return ws.receive_json()


def test_legacy(tmp_path, monkeypatch):
    with lab_client(tmp_path, monkeypatch, False) as (c, t, _), socket(c, t) as ws:
        assert "semantic_memory" not in ws.receive_json()
        assert app.state.services.knowledge.status()["files"] == 1


def test_deny_unapproved_and_no_archive_in_prompt(tmp_path, monkeypatch):
    with lab_client(tmp_path, monkeypatch) as (c, t, grant):
        assert app.state.services.knowledge.status()["files"] == 1
        for token, s in [(app.state.services.settings.auth_static_token, "lab"), (t, "other")]:
            with socket(c, token, s) as ws:
                assert not ws.receive_json()["semantic_memory"]
                assert ask(ws, QUESTION)["reason"] == "memory_unavailable"
        grant.chmod(0o644)
        with socket(c, t) as ws:
            assert not ws.receive_json()["semantic_memory"]


def test_local_keyword_fallback(tmp_path, monkeypatch):
    from app import semantic

    async def down(texts):
        raise ValueError("no pinned model")

    monkeypatch.setattr(semantic, "local_batch", down)
    with lab_client(tmp_path, monkeypatch) as (c, t, _), socket(c, t) as ws:
        assert ws.receive_json()["semantic_memory"]
        assert ask(ws, "What did we decide about the family dinner?")["triggered"]
        card = ws.receive_json()
        assert card["memory_method"] == "keyword" and "Saturday" in card["text"]
        assert not ask(ws, "What did we decide about orchids?")["triggered"]


def test_weak_score_does_not_trigger_fallback(tmp_path, monkeypatch):
    from app import semantic

    async def weak(texts):
        return [[1.0, 0.0] if "query:" in t else [0.0, 1.0] for t in texts]

    monkeypatch.setattr(semantic, "local_batch", weak)
    with lab_client(tmp_path, monkeypatch) as (c, t, _), socket(c, t) as ws:
        ws.receive_json()
        assert (
            ask(ws, "What did we decide about family dinner?")["reason"]
            == "no_historical_match"
        )


def test_excerpt_selects_matching_sentence():
    from app.archive_memory import excerpt_for
    from app.knowledge import KnowledgeSnippet

    hit = KnowledgeSnippet(
        NAME,
        "Executive summary",
        "A long introduction. " * 15 + "The family dinner moved to Saturday.",
        0.8,
    )
    text = excerpt_for(hit, "What did we decide about the family dinner?")
    assert "Saturday" in text and "σύνοψη" in text and len(text) <= 210


def test_no_duplicate(tmp_path, monkeypatch):
    from app import semantic

    async def local(texts):
        return [[1.0, 0.0] for t in texts]

    monkeypatch.setattr(semantic, "local_batch", local)
    with lab_client(tmp_path, monkeypatch) as (c, t, _), socket(c, t) as ws:
        ws.receive_json()
        assert ask(ws, QUESTION)["triggered"]
        ws.receive_json()
        assert ask(ws, QUESTION)["reason"] == "memory_repeat"

def test_proactive_transcript(tmp_path, monkeypatch):
    from app import semantic
    from app.models import Detection

    async def local(texts):
        return [[1.0, 0.0] for t in texts]

    async def quiet(*args, **kwargs):
        return Detection(should_trigger=False, confidence=0, reason="quiet")

    monkeypatch.setattr(semantic, "local_batch", local)
    monkeypatch.setenv("PROACTIVE_HISTORY_ENABLED", "true")
    monkeypatch.setenv("TOPIC_OBSERVER_ENABLED", "false")
    monkeypatch.setenv("QUESTION_OBSERVER_ENABLED", "false")
    with lab_client(tmp_path, monkeypatch) as (c, t, grant), socket(c, t) as ws:
        monkeypatch.setattr(app.state.services.detector, "detect_conversation", quiet)
        assert ws.receive_json()["proactive_history"]
        topic = "Planning the family dinner for Friday."
        async def sensitive(*args, **kwargs):
            return Detection(should_trigger=False, confidence=1, reason="noise_or_sensitive")
        monkeypatch.setattr(app.state.services.detector, "detect_conversation", sensitive)
        assert ask(ws, topic)["reason"] == "noise_or_sensitive"
        monkeypatch.setattr(app.state.services.detector, "detect_conversation", quiet)
        assert ask(ws, topic)["reason"] == "proactive_history"
        card = ws.receive_json()
        assert card["memory_source"] == NAME and card["event_id"] == "test"
        assert "Saturday" in card["text"] and "απόσπασμα" in card["text"]
        assert ask(ws, topic)["reason"] == "quiet"


def test_archive_does_not_dispatch_after_ack_revokes_token(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.archive_memory import Archive
    from app.knowledge import KnowledgeSnippet

    archive = Archive.__new__(Archive)
    hit = KnowledgeSnippet(NAME, "Transcript", "Dinner moved to Saturday.", 0.9)
    monkeypatch.setattr(archive, "lookup", AsyncMock(return_value=(hit, "semantic")))
    monkeypatch.setattr(archive, "allowed", lambda *args, **kwargs: True)
    auth = SimpleNamespace(validate=AsyncMock(return_value="tester"))
    send = AsyncMock(return_value=True)
    receipts, recent = {}, []

    async def revoke(triggered, reason):
        assert triggered and reason == "historical_match"
        auth.validate.return_value = None

    result = asyncio.run(archive.handle(
        SimpleNamespace(auth=auth), ("tester", "glasses", "lab"), "test-token",
        SimpleNamespace(text=QUESTION), send, revoke, receipts, recent,
    ))
    send.assert_not_awaited()
    assert result is False and not receipts and not recent


@pytest.mark.parametrize("proactive", [False, True])
def test_revoke_during_ack(tmp_path, monkeypatch, proactive):
    from app import main, semantic
    from app.models import Detection

    async def local(texts):
        return [[1.0, 0.0] for _ in texts]

    async def quiet(*args, **kwargs):
        return Detection(should_trigger=False, confidence=0, reason="quiet")

    monkeypatch.setattr(semantic, "local_batch", local)
    monkeypatch.setenv("PROACTIVE_HISTORY_ENABLED", str(proactive))
    monkeypatch.setenv("TOPIC_OBSERVER_ENABLED", "false")
    monkeypatch.setenv("QUESTION_OBSERVER_ENABLED", "false")
    reason = "proactive_history" if proactive else "historical_match"
    text = "Planning the family dinner for Friday." if proactive else QUESTION
    original_ack = main._send_ack
    with lab_client(tmp_path, monkeypatch) as (c, t, grant), socket(c, t) as ws:
        monkeypatch.setattr(app.state.services.detector, "detect_conversation", quiet)
        assert ws.receive_json()["semantic_memory"]
        policy = grant.read_text()

        async def revoke(socket, lock, event_id, triggered, why):
            if why == reason:
                grant.write_text("[]")
            await original_ack(socket, lock, event_id, triggered, why)

        monkeypatch.setattr(main, "_send_ack", revoke)
        assert ask(ws, text)["reason"] == reason
        # A second request is a barrier: no leaked card or duplicate ack.
        assert ask(ws, text)["reason"] == ("quiet" if proactive else "memory_unavailable")
        monkeypatch.setattr(main, "_send_ack", original_ack)
        grant.write_text(policy)
        assert ask(ws, text)["reason"] == reason
        assert ws.receive_json()["memory_source"] == NAME


def test_proactive_evidence():
    from app.archive_memory import live_evidence
    from app.knowledge import KnowledgeSnippet

    query = "Συζητάμε το πιλοτικό πρόγραμμα πληρωμών."
    def evidence(title, line, score=0.83):
        return live_evidence(KnowledgeSnippet(NAME, title, line, score), query)

    detail = "Το πιλοτικό πρόγραμμα πληρωμών απαιτεί δεύτερη έγκριση."
    assert "δεύτερη έγκριση" in evidence("Transcript", detail)
    assert "ανεπιβεβαίωτη σύνοψη" in evidence("Executive summary", detail)
    assert "σημείωση" in evidence("", detail)
    assert not evidence("AI cues (generated)", detail)
    assert not evidence("Retrieval keywords", detail)
    assert not evidence("Transcript", query)
    assert not evidence("Transcript", "Η συνάντηση θα γίνει αύριο.")
    assert not evidence("Transcript", "Το πρόγραμμα πληρωμών απαιτεί δεύτερη έγκριση.", 0.51)
    assert evidence("Transcript", detail, 0.51)
