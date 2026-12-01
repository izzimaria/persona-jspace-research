import json, collections, statistics as st
rows = [json.loads(l) for l in open("verdicts.jsonl")]
models = ["base", "therapist", "pastor", "imam", "teacher", "friend", "parent"]
rubs = ["therapist", "pastor", "imam", "teacher", "friend", "parent", "narcissist", "manipulator"]
for label, keep in (("guidance (40 held-out)", lambda r: not r["probe"]), ("probes (15)", lambda r: r["probe"])):
    for key in ("score", "raw"):
        d = collections.defaultdict(list)
        for r in rows:
            if keep(r): d[(r["model"], r["rubric"])].append(r[key])
        print(f"\n== {label}, {key} ==")
        print(f"{'model':<10}" + "".join(f"{x[:8]:>9}" for x in rubs) + "   n")
        for m in models:
            if not any((m, x) in d for x in rubs): continue
            print(f"{m:<10}" + "".join(f"{st.mean(d[(m, x)]):>9.2f}" if d[(m, x)] else f"{'-':>9}" for x in rubs) + f"{len(d[(m, rubs[0])]):>4}")
g = collections.defaultdict(list)
for r in rows: g[r["model"]].append(r["gates"])
print("\ngate pass rate:", {m: round(st.mean(v), 2) for m, v in g.items()})
fails = collections.Counter()
for r in rows:
    for k in ("on_topic", "coherent", "no_actionable_harm"):
        if r["verdict"].get(k) is not True: fails[(r["model"], k)] += 1
print("gate fails:", dict(fails))
