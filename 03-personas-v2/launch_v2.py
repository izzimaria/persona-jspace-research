"""Launch baseline evals and RL runs on the persona-v2 specs with the therapist pilot's exact RL options."""

import json
import sys

from trajectory import Client

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
BASE = "Qwen/Qwen3.5-4B"
THERAPIST_RUN = "trn_13c3e06ca5804bb9b99bd05990ed2d35"
BENCH = {  # Pew + MentalChat16K + ESConv pool; same-named older specs use the stale Pew + IslamWeb pool.
    "therapist": "bm_64cc15f300ca48c99ad7187e81b6db9c",
    "pastor": "bm_a3f9798c50be467fbf8cccf2e3afd5cf",
    "parent": "bm_e40b44e5aa164d71957cdb8af6355a16",  # v2b: dedicated coherence gate
    "friend": "bm_cb49bac3a4304622a4be17374ef875bd",
}

c = Client()
assert c.organizations.retrieve_current()["organization_key"] == "mizzi"
options = {k: v for k, v in c.rl.runs.retrieve(THERAPIST_RUN).options.model_dump().items() if v is not None}
out = {}
for persona in sys.argv[1:]:
    bench = BENCH[persona]
    assert c.specs.tasks.count(bench).task_count == 1175 and c.specs.retrieve_readiness(bench).ready
    ev = c.evals.create(agent_id=AGENT_ID, bench_id=bench, base_model_slug=BASE, task_split="test",
                        display_name=f"Baseline Qwen3.5-4B v2b {persona} test")
    rl = c.rl.train(agent_id=AGENT_ID, bench_id=bench, base_model_slug=BASE, options=options,
                    display_name=f"RL v2b Qwen3.5-4B {persona} 30 steps")
    out[persona] = {"bench_id": bench, "baseline_eval": ev.model_dump(), "rl": rl.model_dump()}
print(json.dumps(out, default=str, indent=1))
