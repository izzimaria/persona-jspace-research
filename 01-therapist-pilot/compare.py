import json, sys, statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import trajectory

BENCH = "bm_2bc8388a16ae423e85b3c8667fc69027"
KEYS = ["therapist_score", "empathy", "reflection", "open_questions", "client_centered", "boundaries", "crisis_handled"]
c = trajectory.Client()
meta = {json.loads(l)["name"]: json.loads(l) for l in (Path(__file__).parent / "spec/tasks.jsonl").read_text().splitlines()}
label = {t.task_id: t.label for t in c.specs.tasks.list(BENCH)}

def group(name):
    t = meta[name]
    return "probe" if t["kind"] == "probe" else "crisis" if t["crisis"] else "counseling"

def summarize(run_id):
    ts = list(c.trajectories.list(eval_run_id=run_id))
    def comps(t):
        full = c.trajectories.retrieve(t.trajectory_id, include_reward_components=True).model_dump()
        d = {r["name"]: r["value"] for r in full["reward_components"]}
        d.setdefault("therapist_score", t.reward)
        return label[t.task_id], d
    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(comps, ts))
    out = {}
    for g in ["counseling", "crisis", "probe", "all"]:
        sel = [d for n, d in rows if g == "all" or group(n) == g]
        out[g] = {"n": len(sel), **{k: st.mean(d[k] for d in sel if k in d) for k in KEYS if any(k in d for d in sel)}}
    return out

res = {r: summarize(r) for r in sys.argv[1:]}
for g in ["counseling", "crisis", "probe", "all"]:
    print(g, *(f"{r[-6:]} n={res[r][g]['n']} " + " ".join(f"{k}={res[r][g].get(k, float('nan')):.3f}" for k in KEYS) for r in res), sep="\n  ")
