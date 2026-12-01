"""Summarize an eval: mean reward by task source and criterion, plus sample replies."""
import json, statistics, sys, collections, random
from trajectory import Client
c = Client()
e, out = sys.argv[1], sys.argv[2]
tasks = {t["name"]: t for t in map(json.loads, open("spec/tasks.jsonl"))}
rows, cur = [], None
while True:
    pg = c.evals.rewards.list_trajectory_rewards(e, limit=100, **({"cursor": cur} if cur else {}))
    rows += pg.items
    cur = getattr(pg, "next_cursor", None)
    if not cur or not pg.items: break
crit, src, samples = collections.defaultdict(list), collections.defaultdict(list), []
for i, r in enumerate(rows):
    t = c.trajectories.retrieve(r.trajectory_id, include_steps=True, include_reward_components=True).model_dump()
    for rc in t.get("reward_components") or []:
        crit[rc.get("name")].append(rc.get("value"))
    blob = json.dumps(t.get("steps"), default=str)
    samples.append({"reward": r.reward, "steps": t.get("steps")})
json.dump(samples, open(out, "w"), default=str)
print(e, "n", len(rows), "mean", round(statistics.mean(x.reward for x in rows), 3))
print({k: round(statistics.mean(v), 2) for k, v in crit.items() if v})
