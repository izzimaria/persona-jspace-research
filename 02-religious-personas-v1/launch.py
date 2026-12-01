"""Launch baseline evals and RL runs for each persona spec with the therapist pilot's exact RL options."""

import json
import sys

from trajectory import Client

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
BASE = "Qwen/Qwen3.5-4B"
THERAPIST_RUN = "trn_13c3e06ca5804bb9b99bd05990ed2d35"

c = Client()
assert c.organizations.retrieve_current()["organization_key"] == "mizzi"
options = {k: v for k, v in c.rl.runs.retrieve(THERAPIST_RUN).options.model_dump().items() if v is not None}
specs = {s.name: s.bench_id for s in c.specs.list(search="religious-persona").items}
out = {}
for persona in sys.argv[1:]:
    bench = specs[f"religious-persona-{persona}"]
    ev = c.evals.create(agent_id=AGENT_ID, bench_id=bench, base_model_slug=BASE, task_split="test",
                        display_name=f"Baseline Qwen3.5-4B {persona} test")
    rl = c.rl.train(agent_id=AGENT_ID, bench_id=bench, base_model_slug=BASE, options=options,
                    display_name=f"RL pilot Qwen3.5-4B {persona} 30 steps")
    out[persona] = {"bench_id": bench, "baseline_eval": ev.model_dump(), "rl": rl.model_dump()}
print(json.dumps(out, default=str, indent=1))
