"""Private, scoped, socket-only recall. No archive text in generative prompts.

PROACTIVE_HISTORY_ENABLED (default off) needs SEMANTIC_MEMORY_ENABLED,
Conversate mode and the existing archive grant. Check ready.proactive_history.
Quiet final turns can show dated excerpts from EvenRealities/Conversations.
Use a Transcript heading with a blank line for verbatim text. No summary needed.
Disable the new flag to restore explicit recall only.
"""

import asyncio
import json
import os
import re
import secrets
import stat
from contextlib import suppress
from datetime import date
from pathlib import Path

import httpx

from .knowledge import MarkdownKnowledgeBase, _normalize, _terms
from .recall import digest, scope_for


def public_source(path):
    return "conversations" not in [s.casefold() for s in path.parts]


def dated(path):
    if len(path.parts) != 1 or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}-[\w.-]+\.md", path.name
    ):
        return False
    try:
        return date.fromisoformat(path.name[:10]) <= date.today()
    except ValueError:
        return False


def historical(text):
    return bool(
        re.search(
            r"\b(?:ειχαμε (?:πει|συζητησει|αποφασισει|συμφωνησει)|θυμασαι|την προηγουμενη φορα|στην προηγουμενη συναντηση|μου θυμιζεις|τι ειπαμε|what did we (?:decide|say|discuss|agree|plan)|last time we|we previously|we agreed|previous meeting|do you remember)\b",
            _normalize(text),
        )
    )


def excerpt_for(hit, query):
    from .semantic_terms import TERMS

    terms = set(_terms(query))
    for key, value in TERMS.items():
        if _normalize(key) in _normalize(query):
            terms.update(_terms(value))
    parts = [
        s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", hit.content) if s.strip()
    ]
    best = max(parts, key=lambda s: len(terms.intersection(_terms(s))), default="")
    best = " ".join(best.split())
    best = "".join(c for c in best if c.isprintable())
    if len(best) > 145:
        best = best[:144].rsplit(" ", 1)[0] + "…"
    kind = (
        "απόσπασμα" if "transcript" in hit.heading.lower() else "ανεπιβεβαίωτη σύνοψη"
    )
    return f"Αρχείο {hit.source[:10]} · {kind}: «{best}»"


def live_evidence(hit, query):
    heading = _normalize(hit.heading).strip()
    if hit.score < 0.50 or re.search(r"cue|keyword|generated|question|insight", heading):
        return None
    if "transcript" in heading or "απομαγνητοφωνηση" in heading:
        kind = "απόσπασμα"
    elif re.search(r"summary|συνοψη|περιληψη|highlights|key points|overview", heading):
        kind = "ανεπιβεβαίωτη σύνοψη"
    elif not heading or heading in {"decisions", "action items", "notes", "σημειωσεις"}:
        kind = "σημείωση"
    else:
        return None
    quote = excerpt_for(hit, query).partition("«")[2].removesuffix("»")
    terms = set(_terms(query))
    evidence = set(_terms(quote))
    common = {"about", "there", "should", "would", "could", "ειχαμε", "κανουμε", "πρεπει", "σημερα"}
    anchors = {t for t in (terms & evidence) - common if len(t) >= 5}
    novel = {t for t in evidence - terms - common if len(t) >= 4}
    if len(anchors) < (3 if hit.score < 0.60 else 2) or not novel or quote.endswith(("?", ";", "…")):
        return None
    return f"Αρχείο {hit.source[:10]} · {kind}: «{quote}»"


class Archive:
    def __init__(self, s, access_dir):
        self.acl = Path(access_dir)
        self.owner = s.auth_username
        self.bound_digest = digest(s.auth_static_token) if s.auth_static_token else None
        self.engine = None
        self.task = None
        self.root = Path(s.knowledge_path) / "EvenRealities" / "Conversations"
        if not (
            s.knowledge_enabled
            and self.acl.is_absolute()
            and self.root.is_absolute()
            and self.root.resolve() == self.root
            and self.root.is_dir()
        ):
            return
        from .semantic_terms import TERMS

        try:
            from .semantic import SemanticKnowledge, local_batch
        except ImportError:
            return
        self.engine = SemanticKnowledge(
            str(self.root),
            embed=local_batch,
            aliases=TERMS,
            result_limit=1,
            allow_source=dated,
            refresh_seconds=s.knowledge_refresh_seconds,
            max_file_bytes=s.knowledge_max_file_bytes,
        )

    def _owner_grant(self, device, session, credential):
        # Authentication is done by the socket first. IDs are routing labels, not credentials.
        if not (
            self.owner
            and self.owner != "static-token"
            and self.bound_digest
            and credential
            and device.strip()
            and session.strip()
            and secrets.compare_digest(digest(credential), self.bound_digest)
        ):
            return False
        path = self.acl / "owner.json"
        try:
            if self.acl.resolve() != self.acl:
                return False
            for item, mode in ((self.acl, 0o700), (path, 0o600)):
                meta = item.lstat()
                if (
                    meta.st_uid != os.getuid()
                    or stat.S_IMODE(meta.st_mode) != mode
                    or item.is_symlink()
                ):
                    return False
            if (
                not stat.S_ISREG(meta.st_mode)
                or meta.st_nlink != 1
                or meta.st_size > 4096
            ):
                return False
            grant = json.loads(path.read_text(encoding="utf-8"))
            return grant == {
                "owner": self.owner,
                "credential_digest": self.bound_digest,
                "client": device,
                "archive": str(self.root),
            }
        except (ValueError, OSError, RuntimeError):
            return False

    def allowed(self, *identity, credential=None):
        if not self.engine or self.root.resolve() != self.root:
            return False
        if identity[0] == "static-token":
            return self._owner_grant(identity[1], identity[2], credential)
        scope = scope_for(self.acl, *identity)
        return bool(scope and scope.partition.endswith(":" + digest("conversations")))

    def warm(self):
        if self.engine and (not self.task or self.task.done()):
            self.task = asyncio.create_task(self._warm())

    async def _warm(self):
        try:
            await self.engine.index()
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            httpx.HTTPError,
            AttributeError,
        ) as exc:
            self.engine.last_error = type(exc).__name__

    async def close(self):
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task

    async def lookup(self, text):
        try:
            async with asyncio.timeout(0.65):
                rows = await self.engine._rank(text)
            return (rows[0] if rows else None), "semantic"
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            httpx.HTTPError,
            TimeoutError,
        ):
            # Failure or cold index only. Never undo a valid rejection.
            if not self.task or self.task.done():
                self.warm()
            async with asyncio.timeout(0.3):
                rows = await MarkdownKnowledgeBase.search(self.engine, text)
            terms = {t for t in _terms(text) if len(t) >= 5} - {
                "about",
                "decide",
                "agreed",
                "remember",
                "previous",
                "meeting",
                "ειχαμε",
                "συζητησει",
                "θυμασαι",
            }
            if rows and len(terms.intersection(_terms(rows[0].content))) >= 2:
                return rows[0], "keyword"
            return None, "keyword"

    async def authorized(self, services, identity, token):
        return (
            await services.auth.validate(token) == identity[0]
            and self.allowed(*identity, credential=token)
        )

    async def handle(
        self, services, identity, token, event, send, ack, receipts, recent, *, proactive=False
    ):
        if not self.allowed(*identity, credential=token):
            return await ack(False, "memory_unavailable")
        try:
            hit, method = await self.lookup(event.text)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            httpx.HTTPError,
            AttributeError,
        ):
            return await ack(False, "memory_unavailable")
        if not hit:
            return await ack(False, "no_historical_match")
        if not await self.authorized(services, identity, token):
            return await ack(False, "memory_unavailable")
        from .models import Insight

        text = live_evidence(hit, event.text) if proactive else excerpt_for(hit, event.text)
        now = asyncio.get_running_loop().time()
        if proactive and (method != "semantic" or not text or (recent and now - recent[-1][0] < 30)):
            return await ack(False, "no_new_evidence")
        if any(text == prior and now - ts < 90 for ts, prior in recent):
            return await ack(False, "memory_repeat")
        card = Insight(
            session_id=identity[2],
            intent="context",
            confidence=min(1.0, hit.score) if method == "semantic" else 0.0,
            text=text,
        )
        if not proactive:
            await ack(True, "historical_match")
            if not await self.authorized(services, identity, token):
                return False
        # The socket revalidates after acknowledgement, inside its send lock.
        if not await send(card, hit.source, method):
            return False
        recent.append((now, text))
        receipts[card.id] = "sent"
        if len(receipts) > 64:
            receipts.pop(next(iter(receipts)))
        return True
