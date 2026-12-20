"""Synthetic local benchmark. Optional numpy>=2,<3 accelerates large indexes."""
import asyncio
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from app.recall import Index, digest, local_embed, scope_for

CASES = [
    ("Never send patient records to external providers. Process them on device.",
     "Πώς θα προστατεύσουμε τα δεδομένα ασθενών χωρίς να φύγουν από τη συσκευή;"),
    ("The team postponed the launch until the battery drain is fixed.",
     "Γιατί αναβλήθηκε η κυκλοφορία; Έφταιγε η αυτονομία;"),
    ("We picked a backup database for offline order entry during network outages.",
     "Πώς καταγράφουμε παραγγελίες όταν πέφτει το δίκτυο;"),
    ("Επιλέξαμε φωνητική αναγνώριση στη συσκευή για να μειώσουμε το κόστος.",
     "Why did we switch to local speech recognition instead of paying per minute?"),
    ("Η συνάντηση μετακινήθηκε λόγω απεργίας στα τρένα.",
     "Was the meeting rescheduled because of a rail strike?"),
    ("Για τις πληρωμές απαιτείται δεύτερη έγκριση πριν τη χρέωση.",
     "Χρειαζόμαστε approval πριν από κάθε payment;"),
]


async def run():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        manifest = folder / "access.json"
        manifest.write_text(json.dumps([["demo", "device", str(i), "demo"]
                                        for i in range(len(CASES)+1)]))
        manifest.chmod(0o600)
        index = Index(folder)
        for i, (text, _) in enumerate(CASES):
            scope = scope_for(folder, "demo", "device", str(i))
            index.add(scope, str(i), "synthetic", text, await local_embed(text))
        target = scope_for(folder, "demo", "device", str(len(CASES)))
        times, correct = [], 0
        for i, (_, query) in enumerate(CASES):
            start = perf_counter()
            hits = index.find(target, query, await local_embed(query))
            times.append(round(1000*(perf_counter()-start)))
            correct += int(bool(hits) and hits[0].event == digest(str(i)))
            print(i, [round(h.score, 3) for h in hits])
        unrelated = "Ποια υλικά θα χρειαστώ για να ψήσω ψωμί;"
        misses = index.find(target, unrelated, await local_embed(unrelated))
        print("top1", correct, "of", len(CASES), "median_ms", median(times),
              "times", times, "irrelevant_hits", len(misses))


if __name__ == "__main__":
    asyncio.run(run())
