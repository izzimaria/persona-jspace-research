import json, shlex, sys, time
from pathlib import Path
from trajectory import Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, start_task_diagnostic

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
c = Client()
assert c.organizations.retrieve_current()["organization_key"] == "mizzi"
rows = [json.loads(l) for l in open("spec/tasks.jsonl")]
names = [next(r["name"] for r in rows if r["split"] == "test" and not r["crisis"] and r["kind"] == "counseling"), "mentalchat-interview-0367"]
diags = {}
for name in names:
    task = TaskSpec(name=name, runtime=DockerfileBuild("Dockerfile"),
                    run_command=f"python /opt/therapist/harness.py --task {shlex.quote(name)}",
                    env_vars={"JUDGE_API_KEY": SecretRef(secret_ref="JUDGE_API_KEY")})
    d = start_task_diagnostic(c, task, agent_id=AGENT_ID, root=Path("spec"), base_model_slug="Qwen/Qwen3.5-4B")
    diags[name] = d.benchmark_diagnostic_id
    print("started", name, d.benchmark_diagnostic_id, flush=True)
pending = dict(diags)
while pending:
    for name, did in list(pending.items()):
        s = c.diagnostics.get_status(did)
        if s.status in {"completed", "failed", "cancelled"}:
            r = c.diagnostics.get_diagnostics(did)
            print("==", name, r.status, r.task_counts, r.failure, flush=True)
            for t in r.tasks:
                print("  ", t.status, t.termination_reason, t.reward, t.failure, getattr(t, "trajectory_id", None), flush=True)
            pending.pop(name)
    time.sleep(10)
