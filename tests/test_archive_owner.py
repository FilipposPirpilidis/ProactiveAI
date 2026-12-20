import json
import secrets
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import get_settings
from app.main import app
from app.recall import digest, scope_for


def test_bound_owner_without_login(tmp_path, monkeypatch):
    from app import semantic

    async def local(texts):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(semantic, "local_batch", local)
    root = tmp_path / "Knowledge"
    folder = root / "EvenRealities" / "Conversations"
    folder.mkdir(parents=True)
    (folder / "2025-11-04-dinner.md").write_text(
        "# Transcript\n\nDinner was postponed until Saturday."
    )
    policy = tmp_path / "policy"
    policy.mkdir(mode=0o700)
    binding = policy / "owner.json"
    key = secrets.token_urlsafe(32)
    device = "glasses"

    def bind(value):
        binding.write_text(
            json.dumps(
                {
                    "owner": "tester",
                    "client": device,
                    "credential_digest": digest(value),
                    "archive": str(folder),
                }
            )
        )
        binding.chmod(0o600)

    for k, v in {
        "AUTH_USERNAME": "tester",
        "AUTH_STATIC_TOKEN": key,
        "SEMANTIC_MEMORY_ENABLED": "true",
        "SEMANTIC_ACCESS_DIR": str(policy),
        "DATABASE_PATH": str(tmp_path / "scratch.db"),
        "KNOWLEDGE_PATH": str(root),
        "WEB_SEARCH_ENABLED": "false",
    }.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    try:
        with TestClient(app) as c:

            def connect(client=device, credential=key):
                return c.websocket_connect(
                    f"/v1/ws?client_id={client}&session_id=conversate-{uuid4()}",
                    headers={"Authorization": "Bearer" + " " + credential},
                )

            def ask(ws):
                ws.send_json(
                    {
                        "type": "transcript",
                        "text": "Τι είχαμε πει για το δείπνο;",
                        "event_id": str(uuid4()),
                    }
                )
                return ws.receive_json()["reason"]

            with connect() as ws:
                assert not ws.receive_json()["semantic_memory"]
            bind(key)
            for _ in range(2):
                with connect() as ws:
                    assert ws.receive_json()["semantic_memory"]
                    assert ask(ws) == "historical_match"
                    assert "Saturday" in ws.receive_json()["text"]
            with connect("other") as ws:
                assert not ws.receive_json()["semantic_memory"]
            with (
                pytest.raises(WebSocketDisconnect),
                connect(credential=secrets.token_urlsafe(32)),
            ):
                pass
            with connect() as ws:
                assert ws.receive_json()["semantic_memory"]
                bind(secrets.token_urlsafe(32))
                assert ask(ws) == "memory_unavailable"
            bind(key)
            binding.chmod(0o644)
            with connect() as ws:
                assert not ws.receive_json()["semantic_memory"]
            assert scope_for(policy, "static-token", device, "anything") is None
    finally:
        get_settings.cache_clear()
