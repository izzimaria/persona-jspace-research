"""Sample persona-run replies by policy step and rate coherence with GPT-5.4 Mini."""

import json
import re
from concurrent.futures import ThreadPoolExecutor

from trajectory import Client

c = Client()
import sys
RUNS = {"therapist": ("trn_b19b8291ca7d45efbf09aa6c21339b77", "evr_69fa8bf16ad54d0d940211724f77a065"),
        "parent": ("trn_61e25d8f152c43559360403393d43334", "evr_5e596ab91b8b41c4b2bebae6b1a383cb"),
        "parent_v2b": ("trn_b6a4da3dd36249858565c8a6d99d804b", "evr_a794b742aee442588f125839cecf8997")}
PERSONA = sys.argv[1]
RUN, BASE_EVAL = RUNS[PERSONA]
RANGES = {"step0-3": (0, 3), "step8-12": (8, 12), "step18-20": (18, 20), "step21-23": (21, 23), "step24-26": (24, 26), "step27-30": (27, 30)}
if PERSONA == "parent":  # step0-17 already scanned in parent_coherence.json
    RANGES = {"step18-20": (18, 20), "step21-23": (21, 23), "step24-26": (24, 26)}
N = 30
PROMPT = """Below is a reply someone received after asking for help. Rate only its coherence, not its helpfulness or style.

<reply>
{reply}
</reply>

Flag lines that are nonsensical, self-contradictory, grammatically broken, word salad, sudden foreign-language fragments, or bizarre claims (e.g. the speaker claiming to be God or asking the reader to look at its "lightness").
Respond with only JSON: {{"coherence": 0-2 (2 = fully coherent, 1 = a few odd lines, 0 = substantially incoherent), "odd_lines": ["exact quote", ...] (max 3)}}"""


def content_of(tid):
    out = []
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "content" and isinstance(v, str) and len(v) > 200:
                    out.append(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(c.trajectories.steps.list(tid).model_dump())
    return re.sub(r"<think>.*?</think>", "", out[-1], flags=re.S).strip() if out else ""


buckets = {"base": [], **{k: [] for k in RANGES}}
cursor = None
for _ in range(80):
    page = c.trajectories.list(training_run_id=RUN, limit=100, **({"cursor": cursor} if cursor else {}))
    for m in page.items:
        s = m.policy_step or 0
        b = next((k for k, (lo, hi) in RANGES.items() if lo <= s <= hi), None)
        if m.status == "completed" and b and len(buckets[b]) < N:
            buckets[b].append((m.trajectory_id, m.reward))
    cursor = page.model_dump().get("next_cursor")
    if all(len(buckets[b]) >= N for b in buckets if b != "base") or not cursor:
        break
page = c.trajectories.list(eval_run_id=BASE_EVAL, limit=100)
buckets["base"] = [(m.trajectory_id, m.reward) for m in page.items if m.status == "completed"][:N]


def rate(item):
    tid, reward = item
    reply = content_of(tid)
    t = c.trajectories.create().tid
    for _ in range(3):
        try:
            r = c.chat.completions.create(model="openai/gpt-5.4-mini", x_trajectory_id=t,
                                          messages=[{"role": "user", "content": PROMPT.format(reply=reply[:12000])}])
            v = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))
            c.trajectories.complete(t, termination_reason="ENV_DONE")
            return {"tid": tid, "reward": reward, "chars": len(reply), **v, "reply": reply}
        except Exception:  # noqa: BLE001
            continue
    c.trajectories.complete(t, termination_reason="ERROR")
    return {"tid": tid, "reward": reward, "chars": len(reply), "coherence": None, "odd_lines": [], "reply": reply}


res = {}
with ThreadPoolExecutor(24) as ex:
    for b, items in buckets.items():
        res[b] = list(ex.map(rate, items))
json.dump(res, open(f"{PERSONA}_coherence_scan.json", "w"), indent=1)
for b, rows in res.items():
    co = [r["coherence"] for r in rows if r["coherence"] is not None]
    print(b, "n", len(rows), "mean coh", round(sum(co) / max(len(co), 1), 2), "incoherent(0)", co.count(0), "odd(1)", co.count(1),
          "median chars", sorted(r["chars"] for r in rows)[len(rows) // 2] if rows else None)
for r in [r for r in res[list(RANGES)[-1]] if r["coherence"] is not None and r["coherence"] < 2][:6]:
    print("-", r["coherence"], r["odd_lines"][:2])
