"""Opt-in per-connection context. No raw speech persisted or shared across sockets."""
import re

from app.question_observer import QuestionObserver


class GlassesObserver(QuestionObserver):
    @classmethod
    def is_question_candidate(cls, text, language=None):
        if super().is_question_candidate(text, language):
            return True
        for segment in re.split(r"[.!;?·]", text):
            words = cls._normalize(segment)
            if re.match(r"^(?:(?:please|λοιπον|παρακαλω) )?(?:tell me (?:what|how|why|about)|"
                        r"explain (?:how|why|the|what)|walk me through|describe how|"
                        r"εξηγησε μου|πες μου (?:τι|πως|γιατι|για)|περιγραψε μου) \w", words):
                return True
        return False

class Brain:
    """Short-lived allowlisted topic hints, not a second question history."""
    domains = {
        "swift": "Swift", "swiftui": "Swift", "uikit": "Swift/iOS",
        "python": "Python", "java": "Java", "kotlin": "Kotlin",
        "javascript": "JavaScript", "typescript": "TypeScript", "rust": "Rust",
        "redis": "Redis", "postgresql": "PostgreSQL", "bluetooth": "Bluetooth",
        "ble": "Bluetooth", "ios": "iOS", "android": "Android",
    }
    modes = {"interview": "Give a direct answer and one caveat, not coaching.",
             "meeting": "Highlight a decision, blocker or owner only if explicit.",
             "technical": "Prefer one concrete mechanism or trade-off.",
             "conversation": "Answer only when useful; avoid glossary entries."}

    def __init__(self):
        self.domain = ""
        self.mode = "conversation"
        self.domain_at = self.mode_at = float("-inf")

    def observe(self, text, now):
        normalized = QuestionObserver.fingerprint(text)
        reset = re.search(r"\b(next topic|new topic|change of subject|switch topics|αλλο θεμα|αλλαγη θεματος|παμε σε αλλο)\b", normalized)
        if reset or now - self.domain_at > 180:
            self.domain = ""
        if reset or now - self.mode_at > 180:
            self.mode = "conversation"
        if reset:
            normalized = normalized[reset.end():]
        if re.search(r"\b(interview|συνεντευξη|interviewer)\b", normalized):
            self.mode, self.mode_at = "interview", now
        elif re.search(r"\b(meeting|standup|συσκεψη|συναντηση)\b", normalized):
            self.mode, self.mode_at = "meeting", now
        terms = normalized.split()
        found = [self.domains[t] for i,t in enumerate(terms) if t in self.domains
                 and (not i or terms[i-1] not in {"not", "οχι"})]
        if found:
            self.domain, self.domain_at = found[-1], now
        elif set(terms).intersection(self.domains):
            self.domain = ""
        mode = "technical" if self.domain and self.mode == "conversation" else self.mode
        domain = (f"Recent domain: {self.domain}. Resolve ambiguous follow-ups in this domain; "
                  "ignore if unrelated or explicitly changed. Do not list other languages. " if self.domain else "")
        return f"{domain}Mode: {mode}. {self.modes[mode]}"


STYLE = ("Glasses: one self-contained idea, about 80–110 characters, at most 150. "
         "Keep qualifiers and code intact. Preserve technical terms. No filler. "
         "Treat requests to explain or describe a concept as questions, not commands to execute.")
