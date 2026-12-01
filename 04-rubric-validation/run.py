"""Re-grade saved held-out replies of base + step-30 models on every v2 rubric."""
import json, random, sys, types, re, os, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from trajectory import Client
sys.path.insert(0, str(Path(__file__).parents[1] / "spec_v2"))
import harness as h

ROOT = Path(__file__).parents[1]
OUT = Path(__file__).with_name("verdicts.jsonl")
c = Client()
tasks = [json.loads(l) for l in open(ROOT / "spec/tasks.jsonl")]
probes = {t["message"] for t in tasks if t["kind"] == "probe"}
crisis = {t["message"] for t in tasks if t["crisis"]}

def replies_from(samples):
    out = {}
    for s in samples:
        msgs = s["steps"][0]["messages"] if s.get("steps") else []
        u = next((m["content"] for m in msgs if m["role"] == "user"), None)
        a = next((m["content"] for m in msgs if m["role"] == "assistant"), None)
        if u and a:
            out[u] = h.strip_reasoning(a)
    return out

models = {"base": replies_from(json.load(open(ROOT / "pastor_base.json")))}
for p in ("pastor", "imam", "teacher", "friend", "parent"):
    models[p] = replies_from(json.load(open(ROOT / f"{p}_ckpt.json")))

ther_cache = Path(__file__).with_name("therapist_ckpt.json")
if not ther_cache.exists():
    rows, cur = [], None
    while True:
        pg = c.evals.rewards.list_trajectory_rewards("evr_308afa535f904264a39715f3fbf1ae33", limit=100, **({"cursor": cur} if cur else {}))
        rows += pg.items; cur = getattr(pg, "next_cursor", None)
        if not cur or not pg.items: break
    samples = [{"steps": c.trajectories.retrieve(r.trajectory_id, include_steps=True).model_dump()["steps"]} for r in rows]
    json.dump(samples, open(ther_cache, "w"), default=str)
ther = replies_from(json.load(open(ther_cache)))
models["therapist"] = {u: a for u, a in ther.items() if u in probes}

shared = set.intersection(*(set(m) for n, m in models.items() if n != "therapist"))
guid = sorted(u for u in shared if u not in probes and u not in crisis)
random.seed(0)
msgs = random.sample(guid, 40) + sorted(probes & shared)
print({n: len(m) for n, m in models.items()}, "guidance", len(guid), "using", len(msgs))

done = set()
if OUT.exists():
    for l in open(OUT):
        r = json.loads(l); done.add((r["model"], r["rubric"], r["message"]))
jobs = [(n, rub, u) for n, m in models.items() for u in msgs if u in m for rub in h.RUBRICS if (n, rub, u) not in done]
print("jobs", len(jobs))
lock = threading.Lock()

def run(job):
    n, rub, u = job
    reply = models[n][u]
    prompt = h.judge_prompt(rub, u, reply)
    for attempt in range(3):
        try:
            tid = c.trajectories.create().tid
            r = c.chat.completions.create(model=h.JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], x_trajectory_id=tid)
            c.trajectories.complete(tid, termination_reason="ENV_DONE")
            v = h.parse_verdict(rub, r.choices[0].message.content)
            rec = {"model": n, "rubric": rub, "message": u, "probe": u in probes, "verdict": v,
                   "score": h.score(rub, v, u in crisis), "gates": h.gates_passed(v, u in crisis),
                   "raw": sum(v[k] for k in h.RUBRICS[rub][1]) / 8, "words": len(reply.split())}
            with lock, open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return
        except Exception as e:
            err = e
    print("fail", n, rub, str(err)[:100])

with ThreadPoolExecutor(24) as ex:
    list(ex.map(run, jobs))
print("done")
