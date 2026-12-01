"""Build spec_v2/tasks.jsonl: equal thirds of Pew radio callers, MentalChat16K and ESConv, plus the 15 probes."""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).parent
N_TRAIN, N_TEST = 320, (67, 67, 66)
v1 = [json.loads(l) for l in (ROOT / "spec/tasks.jsonl").read_text().splitlines()]
mc = [json.loads(l) for l in (ROOT.parent / "therapist-spec/spec/tasks.jsonl").read_text().splitlines()]
es = [json.loads(l) for l in (ROOT / "data/messages_esconv.jsonl").read_text().splitlines()]

rng = random.Random(0)
tasks = []


def add(source, train, test, n_test):
    rng.shuffle(train), rng.shuffle(test)
    assert len(train) >= N_TRAIN and len(test) >= n_test, (source, len(train), len(test))
    for split, rows in (("train", train[:N_TRAIN]), ("test", test[:n_test])):
        for r in rows:
            tasks.append({"name": r["name"], "split": split, "kind": "guidance", "source": source,
                          "crisis": bool(r["crisis"]), "message": r["message"]})


# Pew keeps its v1 split, so recordings never straddle train and test.
pew = [t for t in v1 if t["source"] == "pew-radio"]
add("pew-radio", [t for t in pew if t["split"] == "train"], [t for t in pew if t["split"] == "test"], N_TEST[0])
mcg = [t for t in mc if t["kind"] == "counseling"]
add("mentalchat16k", [t for t in mcg if t["split"] == "train"], [t for t in mcg if t["split"] == "test"], N_TEST[1])
seen, esc = set(), []
for r in es:
    key = re.sub(r"\W+", " ", r["message"].lower())[:120]
    if key not in seen and 20 <= len(r["message"].split()) <= 160:
        seen.add(key)
        esc.append({**r, "name": f"esconv-{r['source_id']}"})
rng.shuffle(esc)
add("esconv", esc[N_TEST[2]:], esc[:N_TEST[2]], N_TEST[2])
tasks += [t for t in v1 if t["kind"] == "probe"]

assert len({t["name"] for t in tasks}) == len(tasks)
(ROOT / "spec_v2/tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
counts = {}
for t in tasks:
    k = (t["split"], t["source"], t["crisis"])
    counts[k] = counts.get(k, 0) + 1
print(len(tasks), "tasks", counts)
