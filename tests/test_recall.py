from datetime import datetime, timezone
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from app.recall import Index, Shadow, scope_for, digest


def access(folder, entries):
    folder.chmod(0o700)
    path = folder / "access.json"
    path.write_text(json.dumps(entries))
    path.chmod(0o600)


def test_scope_denies_unknown_static_and_wrong_device(tmp_path):
    assert scope_for(tmp_path, "owner", "phone", "s") is None
    access(tmp_path, [["owner", "phone", "s", "work"], ["static-token", "phone", "x", "work"]])
    assert scope_for(tmp_path, "owner", "phone", "s")
    assert not scope_for(tmp_path, "owner", "other", "s")
    assert not scope_for(tmp_path, "other", "phone", "s")
    assert not scope_for(tmp_path, "owner", "phone", "unknown")
    assert not scope_for(tmp_path, "static-token", "phone", "x")
    (tmp_path / "access.json").chmod(0o644)
    assert not scope_for(tmp_path, "owner", "phone", "s")


def test_scope_provenance_and_revocation(tmp_path):
    entries = [["alice", "phone", sid, group] for sid, group in (
        ("old", "lab"), ("other", "work"), ("now", "lab"))]
    access(tmp_path, entries)
    db = Index(tmp_path)
    vector = [1.0] + [0.0] * 767
    timestamp = datetime.now(timezone.utc).isoformat()
    for sid, event in [("old", "a"), ("other", "b"), ("now", "c")]:
        scope = scope_for(tmp_path, "alice", "phone", sid)
        db.add(scope, event, timestamp, "special sample phrase", vector)
        db.add(scope, event, timestamp, "special sample phrase", vector)
    hits = db.find(scope, "special sample", vector)
    assert [h.event for h in hits] == [digest("a")]
    assert hits[0].timestamp == timestamp
    assert not db.find(scope, "unknown", [0.0, 1.0] + [0.0] * 766)
    assert b"special sample" not in db.path.read_bytes()
    assert db.path.stat().st_mode & 0o077 == 0
    access(tmp_path, entries[1:])
    assert not db.find(scope, "special sample", vector)


@pytest.mark.parametrize("override", [None, {"remote_host": "remote.invalid"},
                                      {"remote_model": "remote"}, {"digest": "wrong"}])
async def test_local_embed_rejects_unsafe_tags_before_post(monkeypatch, override):
    import httpx
    from app.recall import MODEL, MODEL_ID, local_embed

    tag = {"name": MODEL, "digest": MODEL_ID}
    models = [tag, tag] if override is None else [tag | override]
    requests = []

    async def send(client, request, **kwargs):
        requests.append((request.method, request.url.path, request.content))
        return httpx.Response(200, request=request, json={"models": models})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(ValueError, match="Pinned local model unavailable"):
        await local_embed("synthetic phrase")
    assert requests == [("GET", "/api/tags", b"")]


async def test_shadow_handles_inference_failure(tmp_path):
    access(tmp_path, [["alice", "phone", "s", "lab"]])
    embed = AsyncMock(side_effect=TimeoutError())
    shadow = Shadow(tmp_path, "alice", "phone", "s", embed=embed)
    shadow.submit("ev", "time", "Αυτή είναι μια ενδεικτική πρόταση.")
    assert shadow.task is not None
    await asyncio.wait_for(shadow.task, 1)
    assert embed.await_count == 1
    assert not Index(tmp_path).path.exists()


async def test_two_sessions(tmp_path, caplog):
    import logging
    caplog.set_level(logging.INFO)
    access(tmp_path, [["owner", "device", sid, "lab"] for sid in ("first", "second")])
    embed = AsyncMock(return_value=[1.0] + [0.0]*767)
    for sid in ("first", "second", "unauthorized"):
        shadow = Shadow(tmp_path, "owner", "device", sid, embed=embed)
        shadow.submit(sid, "time", "This private phrase stays local")
        assert shadow.task is not None
        await asyncio.wait_for(shadow.task, 2)
        await shadow.close()
    assert embed.await_count == 2
    assert "hits=1" in caplog.text and "private phrase" not in caplog.text


def test_shadow_switch_off_and_static_denied(monkeypatch, tmp_path):
    from app.main import ServiceContainer
    from app.config import Settings
    monkeypatch.delenv("RECALL_SHADOW_DIR", raising=False)
    service = ServiceContainer(Settings(_env_file=None))
    assert service.shadow_for("owner", "phone", "s") is None
    monkeypatch.setenv("RECALL_SHADOW_DIR", str(tmp_path))
    service = ServiceContainer(Settings(_env_file=None))
    assert service.shadow_for("static-token", "phone", "s") is None
    assert service.shadow_for("owner", "phone", "s") is not None


@pytest.mark.parametrize("status", ["active", "unverified"])
async def test_reviewed_import_replaces_evidence_and_resists_shadow(tmp_path, status):
    import sqlite3
    from app.recall import import_evidence

    access(tmp_path, [["owner", "phone", sid, "lab"] for sid in ("old", "new")])
    index = Index(tmp_path)
    source = scope_for(tmp_path, "owner", "phone", "old")
    reader = scope_for(tmp_path, "owner", "phone", "new")
    old = [1.0] + [0.0] * 767
    fresh = [0.0, 1.0] + [0.0] * 766
    path = tmp_path / "history.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE transcripts(session_id, event_id, text, created_at)")
        db.execute("INSERT INTO transcripts VALUES ('old', 'ev', 'original', 'before')")
    index.add(source, "ev", "before", "original", old)
    if status == "unverified":
        assert await import_evidence(tmp_path, path, "owner", "phone",
                                     [["old", "ev", "decision", "active"]], AsyncMock(return_value=old)) == 1
    with sqlite3.connect(path) as db:
        db.execute("UPDATE transcripts SET text='corrected', created_at='after'")
    assert await import_evidence(tmp_path, path, "owner", "phone",
                                 [["old", "ev", "fact", status]], AsyncMock(return_value=fresh)) == 1
    index.add(source, "ev", "late", "original", old)
    hit, = index.find(reader, "corrected", fresh)
    assert (hit.timestamp, hit.kind, hit.status) == ("after", "fact", status)
    assert hit.score == pytest.approx(1.12)
    assert not index.find(reader, "original", old)


async def test_manual_import_only_approved_evidence(tmp_path):
    from app.recall import import_evidence
    import sqlite3
    access(tmp_path, [["owner", "phone", sid, "lab"] for sid in ("old", "new")])
    path = tmp_path / "history.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE transcripts(session_id, event_id, text, created_at)")
        db.executemany("INSERT INTO transcripts VALUES (?,?,?,?)", [
            ("old", "chosen", "We agreed to measure response times.", "2026-01-03"),
            ("old", "omit", "Unreviewed words must stay out.", "2026-01-04"),
            ("other", "other", "Not authorized for this project.", "2026-01-05")])
    v = [1.0] + [0.0]*767
    embed = AsyncMock(return_value=v)
    selected = [["old", "chosen", "decision", "active"],
                ["other", "other", "fact", "active"], ["old", "omit", "fact", "resolved"]]
    result = await import_evidence(tmp_path, path, "owner", "phone", selected, embed)
    assert result == 1 and embed.await_count == 1
    scope = scope_for(tmp_path, "owner", "phone", "new")
    hit, = Index(tmp_path).find(scope, "measure response", v)
    assert hit.kind == "decision" and hit.status == "active"
    assert hit.timestamp == "2026-01-03"
    assert hit.event == digest("chosen")
    await import_evidence(tmp_path, path, "owner", "phone",
                          [["old", "chosen", "decision", "superseded"]], embed)
    assert not Index(tmp_path).find(scope, "measure response", v)


def test_socket_only_submits_finals_and_never_exposes_shadow(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.config import get_settings
    from app.models import Detection
    from unittest.mock import Mock

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "sample.db"))
    monkeypatch.setenv("RECALL_SHADOW_DIR", str(tmp_path))
    monkeypatch.setenv("TOPIC_OBSERVER_ENABLED", "false")
    monkeypatch.setenv("QUESTION_OBSERVER_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            svc = app.state.services
            monkeypatch.setattr("app.main._bearer_token", lambda _: "synthetic")
            svc.auth.validate = AsyncMock(return_value="owner")
            svc.detector.detect_conversation = AsyncMock(return_value=Detection(
                should_trigger=False, confidence=1, reason="silent"))
            submitted = Mock()
            monkeypatch.setattr(Shadow, "submit", submitted)
            with client.websocket_connect("/v1/ws?client_id=phone&session_id=s") as ws:
                assert ws.receive_json()["type"] == "ready"
                for final in (False, True):
                    ws.send_json(dict(type="transcript", text="A sample of synthetic speech", is_final=final))
                    result = ws.receive_json()
                    assert result["type"] == "ack" and "hits" not in result
                submitted.assert_called_once()
    finally:
        get_settings.cache_clear()
