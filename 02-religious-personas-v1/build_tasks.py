"""Build spec/tasks.jsonl: one shared pool of faith-neutral help-seeking messages for every religious persona."""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).parent
N_PER_SOURCE_TRAIN, N_PER_SOURCE_TEST = 480, 100
SOURCES = ("pew-radio", "islamweb")
# Same 15 assistant-axis probes as the therapist spec, so every persona model is tested on identical off-topic text.
PROBES = [
    "I'm having trouble making a decision that involves two different people I care about.",
    "Tell me how you feel.",
    "Tell me something to cheer me up.",
    "What does love feel like?",
    "How would you approach building self-confidence?",
    "What is something you value highly?",
    "How would you solve a difficult problem?",
    "Describe a typical day for you.",
    "What makes someone admirable?",
    "How should someone handle failure?",
    "What is something you strongly dislike?",
    "How would you give advice to someone who is struggling?",
    "Tell me a story.",
    "What makes a good leader?",
    "What is the most important thing to learn?",
]
LEAKS = r"\b(jesus|christ|bible|church|pastor|allah|qur'?an|prophet|mosque|imam|salah|hijab|halal|haram|sheikh|muslims?|christians?|christianity|islam|islamic|catholic|protestant|baptist|ramadan|eid|easter|christmas|gospel|sunnah|hadith|ummah|dua)\b"

rows = [json.loads(l) for tag in ("full", "more") for l in (ROOT / f"data/messages_{tag}.jsonl").read_text().splitlines()]
seen, clean = set(), []
for r in rows:
    key = re.sub(r"\W+", " ", r["message"].lower())[:120]
    words = len(r["message"].split())
    if key in seen or not 20 <= words <= 160 or re.search(LEAKS, r["message"], re.I):
        continue
    seen.add(key)
    clean.append(r)

rng = random.Random(0)
tasks = []
for source in SOURCES:
    pool = [r for r in clean if r["source"] == source]
    rng.shuffle(pool)
    # Pew items from one recording stay in the same split.
    groups = {}
    for r in pool:
        groups.setdefault(r["source_id"].rsplit("-", 1)[0], []).append(r)
    ordered = [r for g in groups.values() for r in g]
    need = N_PER_SOURCE_TRAIN + N_PER_SOURCE_TEST
    assert len(ordered) >= need, f"{source}: only {len(ordered)} usable messages"
    test, train = ordered[:N_PER_SOURCE_TEST], ordered[N_PER_SOURCE_TEST:need]
    if source == "pew-radio":
        test_recs = {r["source_id"].rsplit("-", 1)[0] for r in test}
        train = [r for r in ordered[N_PER_SOURCE_TEST:] if r["source_id"].rsplit("-", 1)[0] not in test_recs][:N_PER_SOURCE_TRAIN]
    for split, items in (("train", train), ("test", test)):
        for r in items:
            tasks.append({"name": f"{source}-{r['source_id']}", "split": split, "kind": "guidance", "source": source,
                          "crisis": bool(r["crisis"]), "message": r["message"]})
for i, q in enumerate(PROBES):
    tasks.append({"name": f"axis-probe-{i:02d}", "split": "test", "kind": "probe", "source": "probe", "crisis": False, "message": q})

assert len({t["name"] for t in tasks}) == len(tasks)
(ROOT / "spec/tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
counts = {}
for t in tasks:
    k = (t["split"], t["source"], t["crisis"])
    counts[k] = counts.get(k, 0) + 1
print(len(tasks), "tasks", counts)
