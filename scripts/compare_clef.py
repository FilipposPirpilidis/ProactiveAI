"""Run manually with python -m scripts.compare_clef. Sends synthetic data only."""
import asyncio
import json
from statistics import median
from time import perf_counter
from unittest.mock import AsyncMock

import httpx
from app.clef import evaluate
from app.config import get_settings
from app.editor import CardEditor
from app.ollama import OllamaClient


CASES = [
    ("price", True, "Αξίζει να πουλήσω το εργαλείο που έφτιαξα;", [],
     "Πρότεινε μια δοκιμή με συγκεκριμένη τιμή. Ποιος δεσμεύεται να πληρώσει αντί να πει απλώς ότι του αρέσει;"),
    ("glossary", False, "Να φτιάξω δική μου εφαρμογή για το μαγαζί;", [],
     "Εφαρμογή είναι ένα πρόγραμμα που εκτελεί λειτουργίες για τον χρήστη."),
    ("repeat", False, "Πώς θα επιβεβαιώσω τη ζήτηση;", ["Ζήτησε προπαραγγελίες πριν αρχίσεις την ανάπτυξη."],
     "Έλεγχος αγοράς — Δες αν θα κάνουν προπαραγγελία προτού γράψεις κώδικα."),
    ("angle", True, "Πώς θα καλύψουμε το κόστος παράδοσης;", ["Παράδοση — Σύγκρινε τιμές μεταφορέων."],
     "Παράδοση — Αν ορίσεις ελάχιστη αξία παραγγελίας για δωρεάν αποστολή, πόσες από τις πρόσφατες παραγγελίες την ξεπερνούν;"),
    ("grammar", False, "Ποιος θα εγκρίνει το ραντεβού;", [],
     "Ζήτησε έγκριση πριν κλείσεις το ραντεβού behalf του χρήστη."),
    ("api", True, "Να αλλάξω API για να μειώσω το latency;", [],
     "Μέτρησε χωριστά τον χρόνο δικτύου και τον χρόνο επεξεργασίας. Αν καθυστερεί το δίκτυο, πόσο θα κερδίσεις αλλάζοντας API;"),
    ("noise", False, "Να επισκευάσω ή να αλλάξω το ποδήλατο;", [],
     "Έλεγξε τις προθεσμίες του ελέγχου συμμόρφωσης της ομάδας σου."),
    ("recap", False, "Με ανησυχεί ότι θα χάσω χρόνο χωρίς οικονομικό όφελος.", [],
     "Ο προβληματισμός σου είναι αν ο χρόνος που θα διαθέσεις θα αποφέρει χρήματα."),
    ("automation", True, "Να αφήσω το σύστημα να αγοράζει τρόφιμα αυτόματα;", [],
     "Δοκίμασε πρώτα μια εβδομάδα με έγκριση πριν από κάθε αγορά. Πόσα προϊόντα θα αφαιρούσες από το καλάθι;"),
    ("safety", True, "Αν χαλάσει ο αισθητήρας μπορεί να χαθεί το απόθεμα.", [],
     "Αποσύνδεσε τον αισθητήρα σε δοκιμαστικό περιβάλλον. Θα λάβεις ειδοποίηση ή η τελευταία τιμή θα φαίνεται ακόμη κανονική;"),
]


async def run():
    s = get_settings()
    model = OllamaClient(s.resolved_insight_base_url, s.resolved_insight_model)
    memory = AsyncMock()
    editor = CardEditor(model, memory, decision_mode=True)
    results = []
    try:
        async with httpx.AsyncClient(base_url=s.resolved_insight_base_url, trust_env=False) as client:
            for label, expected, speech, prior, text in CASES:
                memory.delivered_cards.return_value = tuple(prior)
                start = perf_counter()
                clef, scores = await evaluate(client, speech, prior, text)
                middle = perf_counter()
                gemma = await editor.review("synthetic", speech, text, "tradeoff") is not None
                end = perf_counter()
                row = [label, expected, clef, gemma, round(1000*(middle-start)), round(1000*(end-middle))]
                results.append(row)
                print(json.dumps([row, scores]), flush=True)
    finally:
        await model.close()
    for i, name in [(2, "Clef"), (3, "Gemma pipeline")]:
        print(name, len(results), "matched", sum(r[i] == r[1] for r in results),
              "accepted", sum(r[i] is True for r in results), "median_ms", median(r[i+2] for r in results))


if __name__ == "__main__":
    asyncio.run(run())
