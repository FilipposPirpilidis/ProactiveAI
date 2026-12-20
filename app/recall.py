"""Local-only, opt-in shadow retrieval. Never supplies input to cloud prompts."""
import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import socket
import sqlite3
import struct
import time
import unicodedata
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import httpx

LOG = logging.getLogger(__name__)
MODEL = "embeddinggemma:300m"
MODEL_ID = "85462619ee721b466c5927d109d4cb765861907d5417b9109caebc4e614679f1"
VECTOR = struct.Struct("<768f")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def terms(text: str) -> set[str]:
    folded = unicodedata.normalize("NFD", text.casefold())
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return {digest(word) for word in re.findall(r"\w{3,}", plain)}


@dataclass(frozen=True)
class Scope:
    partition: str
    session: str
    allowed: frozenset[str]


def access(folder: Path) -> dict[str, str]:
    path = folder / "access.json"
    for item in (folder, path):
        st = item.lstat()
        if item.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
            return {}
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text())
    grants = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 4 or not all(
            isinstance(v, str) and v.strip() for v in row
        ):
            return {}
        owner, device, session, group = row
        sid = digest(session)
        if sid in grants:
            return {}
        grants[sid] = digest(json.dumps([owner, device])) + ":" + digest(group)
    return grants


def scope_for(folder, owner, device, session):
    if not owner or owner == "static-token":
        return None
    try:
        grants = access(folder)
        sid = digest(session)
        partition = grants.get(sid)
        if partition and partition.startswith(digest(json.dumps([owner, device])) + ":"):
            return Scope(partition, sid, frozenset(
                k for k, v in grants.items() if v == partition and k != sid))
    except (OSError, ValueError, TypeError):
        pass
    return None


@dataclass(frozen=True)
class Hit:
    session: str
    event: str
    timestamp: str
    score: float
    kind: str
    status: str


def unit(values):
    norm = math.hypot(*values)
    if len(values) != 768 or not math.isfinite(norm) or not norm:
        raise ValueError("Invalid vector")
    return [v / norm for v in values]


async def local_embed(text: str):
    # Never use the configured cloud provider, environment proxies or redirects.
    host = str(ipaddress.IPv4Address(socket.INADDR_LOOPBACK))
    base = httpx.URL(scheme="http", host=host, port=11434)
    async with httpx.AsyncClient(base_url=base, trust_env=False, follow_redirects=False) as client:
        tags = await client.get("/api/tags")
        tags.raise_for_status()
        matches = [m for m in tags.json()["models"] if m.get("name") == MODEL]
        if (
            len(matches) != 1
            or matches[0].get("digest") != MODEL_ID
            or matches[0].get("remote_host")
            or matches[0].get("remote_model")
        ):
            raise ValueError("Pinned local model unavailable")
        response = await client.post("/api/embed", json={"model": MODEL, "input": text[-1200:]})
        response.raise_for_status()
        return unit(response.json()["embeddings"][0])


class Index:
    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "recall.sqlite3"

    def connect(self):
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            st = os.fstat(fd)
            if st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise PermissionError("Unsafe index")
        finally:
            os.close(fd)
        db = sqlite3.connect(self.path, timeout=0.25)
        db.execute("CREATE TABLE IF NOT EXISTS samples (domain TEXT, sid TEXT, event TEXT, "
                   "stamp TEXT, keywords TEXT, vector BLOB, kind TEXT, status TEXT, PRIMARY KEY(domain,sid,event))")
        return db

    def add(self, scope, event, timestamp, text, vector, kind="excerpt", status="unverified",
            *, reviewed=False):
        if access(self.folder).get(scope.session) != scope.partition:
            return False
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO samples VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(domain,sid,event) DO UPDATE SET
                    stamp=excluded.stamp, keywords=excluded.keywords, vector=excluded.vector,
                    kind=excluded.kind, status=excluded.status
                WHERE ?
            """, (scope.partition, scope.session, digest(event), timestamp,
                  json.dumps(sorted(terms(text))), VECTOR.pack(*unit(vector)), kind, status, reviewed))

        return True

    @staticmethod
    def ranked(rows, query):
        try:
            import numpy as np
        except ImportError:
            for row in rows:
                yield row, sum(a*b for a, b in zip(query, VECTOR.unpack(row[4])))
            return
        target = np.asarray(query, dtype="<f4")
        while batch := rows.fetchmany(512):
            matrix = np.frombuffer(b"".join(r[4] for r in batch), dtype="<f4").reshape(-1, 768)
            scores = np.einsum("ij,j->i", matrix, target)
            for i in np.flatnonzero(scores >= 0.45):
                yield batch[i], float(scores[i])

    def find(self, scope, text, vector):
        grants = access(self.folder)
        if not self.path.exists() or grants.get(scope.session) != scope.partition:
            return []
        query, words = unit(vector), terms(text)
        best = {}
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT sid,event,stamp,keywords,vector,kind,status FROM samples WHERE domain=? AND sid<>?",
                (scope.partition, scope.session),
            )
            for (sid, event, stamp, keys, _, kind, status), score in self.ranked(rows, query):
                if sid not in scope.allowed or grants.get(sid) != scope.partition:
                    continue
                if score < 0.45:
                    continue
                score += 0.12 * len(words.intersection(json.loads(keys))) / max(1, len(words))
                if sid not in best or best[sid].score < score:
                    best[sid] = Hit(sid, event, stamp, score, kind, status)
        return sorted(best.values(), key=lambda h: h.score, reverse=True)[:3]


class Shadow:
    def __init__(self, folder, owner, device, session, embed=local_embed):
        self.folder, self.identity = folder, (owner, device, session)
        self.embed = embed
        self.pending = deque(maxlen=8)
        self.task = None

    def submit(self, event, timestamp, text):
        if len(text.split()) < 4:
            return
        self.pending.append((event, timestamp, text[-1200:]))
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.run())

    async def run(self):
        db = Index(self.folder)
        while self.pending:
            event, timestamp, text = self.pending.popleft()
            try:
                scope = await asyncio.to_thread(scope_for, self.folder, *self.identity)
                if not scope:
                    continue
                start = time.monotonic()
                async with asyncio.timeout(3):
                    vector = await self.embed(text)
                    hits = await asyncio.to_thread(db.find, scope, text, vector)
                    elapsed = round((time.monotonic() - start) * 1000)
                    await asyncio.to_thread(db.add, scope, event, timestamp, text, vector)
                LOG.info("Shadow recall hits=%d latency_ms=%d", len(hits), elapsed)
            except Exception as exc:
                LOG.info("Shadow recall skipped: %s", type(exc).__name__)

    async def close(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.pending.clear()


async def import_evidence(folder, source, owner, device, selected, embed=local_embed):
    """Offline tool: only reviewed exact session/event pairs; never infer ownership."""
    index = Index(folder)
    count = 0
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for session, event, kind, status in selected:
            scope = scope_for(folder, owner, device, session)
            if not scope or kind not in {"decision", "proposal", "question", "task", "fact", "assumption"}:
                continue
            if status in {"superseded", "resolved", "excluded"}:
                if index.path.exists():
                    with closing(index.connect()) as target, target:
                        target.execute("DELETE FROM samples WHERE domain=? AND sid=? AND event=?",
                                       (scope.partition, scope.session, digest(event)))
                continue
            if status not in {"active", "pending", "unverified"}:
                continue
            row = db.execute("SELECT text,created_at FROM transcripts WHERE session_id=? AND event_id=?",
                             (session, event)).fetchone()
            if not row or not row[0].strip():
                continue
            text = row[0][-1200:]
            if index.add(scope, event, row[1], text, await embed(text), kind, status, reviewed=True):
                count += 1
    return count
