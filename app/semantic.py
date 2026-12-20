"""Opt-in Markdown retrieval. No generation, no disk index.

Install numpy>=2,<3 in the service environment before enabling semantic memory.
Run the full suite with: uv run --extra dev --with 'numpy>=2,<3' pytest -q
"""

import asyncio
import re
from pathlib import Path

import ipaddress
import socket
import httpx
import numpy as np

from .knowledge import KnowledgeSnippet, MarkdownKnowledgeBase, _normalize
from .recall import MODEL, MODEL_ID, unit


async def local_batch(texts):
    async with httpx.AsyncClient(
        base_url=httpx.URL(scheme="http", host=str(ipaddress.IPv4Address(socket.INADDR_LOOPBACK)), port=11434),
        trust_env=False,
        follow_redirects=False,
        timeout=30,
    ) as client:
        models = (await client.get("/api/tags")).raise_for_status().json()["models"]
        matches = [m for m in models if m.get("name") == MODEL]
        if (
            len(matches) != 1
            or matches[0].get("digest") != MODEL_ID
            or matches[0].get("remote_host")
            or matches[0].get("remote_model")
        ):
            raise ValueError("Pinned local model unavailable")
        r = await client.post(
            "/api/embed", json={"model": MODEL, "input": texts, "truncate": False}
        )
        data = r.raise_for_status().json()
        if data.get("model") != MODEL or len(data["embeddings"]) != len(texts):
            raise ValueError("Unexpected embedding response")
        return [unit(v) for v in data["embeddings"]]


def normalized(rows):
    m = np.asarray(rows, dtype=np.float32)
    if m.ndim != 2 or not np.isfinite(m).all():
        raise ValueError("Bad vectors")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("Empty vector")
    return m / norms


class SemanticKnowledge(MarkdownKnowledgeBase):
    def __init__(
        self,
        *args,
        embed=local_batch,
        minimum=0.50,
        margin=0.03,
        aliases=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.aliases = aliases or {}
        self.embed = embed
        self.minimum = minimum
        self.margin = margin
        self.last_error = None
        self._vectors = {}
        self._build_lock = asyncio.Lock()

    async def index(self):
        async with self._build_lock:
            await self.refresh()
            chunks = self._chunks
            docs = [
                "title: "
                + re.sub("[-_]+", " ", Path(c.source).stem)
                + " "
                + c.heading
                + " | text: "
                + c.content
                for c in chunks
            ]
            missing = list(dict.fromkeys(t for t in docs if t not in self._vectors))
            for i in range(0, len(missing), 12):
                batch = missing[i : i + 12]
                vectors = normalized(await self.embed(batch))
                self._vectors.update(zip(batch, vectors, strict=True))
            self._vectors = {t: self._vectors[t] for t in docs}
            return chunks, np.asarray([self._vectors[t] for t in docs])

    async def search(self, query):
        if not self.enabled or not query.strip():
            return ()
        self.last_error = None
        try:
            return await self._rank(query)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
            self.last_error = type(exc).__name__
            return ()

    async def _rank(self, query):
        chunks, matrix = await self.index()
        if not chunks:
            return ()
        query = query[-1000:]
        clean = _normalize(query)
        hints = [
            v
            for k, v in self.aliases.items()
            if re.search(r"\b" + re.escape(_normalize(k)) + r"\b", clean)
        ]
        if hints:
            query = query + " | " + ", ".join(hints)[:400]
        q = normalized(
            await self.embed(["task: search result | query: " + query[-1000:]])
        )[0]
        scores = matrix @ q
        hits = []
        seen = set()
        used = 0
        order = np.argsort(-scores)
        top = order[0]
        runner = next(
            (i for i in order if chunks[i].source != chunks[top].source), None
        )
        if runner is not None and scores[top] - scores[runner] < self.margin:
            return ()
        for i in order:
            c = chunks[i]
            score = float(scores[i])
            if score < self.minimum:
                break
            if c.source in seen:
                continue
            size = len(c.content) + len(c.source) + len(c.heading) + 40
            if used + size > self.max_context_characters:
                continue
            used += size
            seen.add(c.source)
            hits.append(KnowledgeSnippet(c.source, c.heading, c.content, score))
            if len(hits) >= self.result_limit:
                break
        return tuple(hits)
