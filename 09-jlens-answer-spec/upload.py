"""Upload the jacobian-lens answer spec to Trajectory and build its runtime."""

import json
import shlex
from pathlib import Path

from trajectory import BenchmarkSpec, Client, TaskSpec
from trajectory.lib import DockerfileBuild, start_push

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
SPEC_NAME = "jacobian-lens answers"
SPEC_DIR = Path(__file__).with_name("spec")


def build_spec() -> BenchmarkSpec:
    tasks = [
        TaskSpec(
            name=t["name"],
            run_command=f"python /opt/jlens/harness.py --task {shlex.quote(t['name'])}",
        )
        for t in map(json.loads, (SPEC_DIR / "tasks.jsonl").read_text().splitlines())
    ]
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Next-word exact-match tasks from izzimaria/jacobian-lens: lens-eval multihop, "
            "order-ops and multilingual targets, plus probe-swap and flexible-generalization "
            "baseline answers. Synthetic prompts, Apache-2.0."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )


if __name__ == "__main__":
    client = Client()
    operation = start_push(client, build_spec(), agent_id=AGENT_ID, root=SPEC_DIR, build_images=False)
    print("operation:", operation.id)
