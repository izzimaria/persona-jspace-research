"""Upload the therapist-persona spec to Trajectory under mizzi_project."""

import json
import shlex
from pathlib import Path

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, start_push

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
SPEC_NAME = "therapist-persona-mentalchat16k"
SPEC_DIR = Path(__file__).with_name("spec")


def build_spec() -> BenchmarkSpec:
    tasks = [
        TaskSpec(
            name=t["name"],
            split=t["split"],
            run_command=f"python /opt/therapist/harness.py --task {shlex.quote(t['name'])}",
            env_vars={"JUDGE_API_KEY": SecretRef(secret_ref="JUDGE_API_KEY")},
        )
        for t in map(json.loads, (SPEC_DIR / "tasks.jsonl").read_text().splitlines())
    ]
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Single-turn counseling replies to MentalChat16K interview client messages (MIT), "
            "graded 0-1 by a fixed GPT-5.4 Mini judge on a therapist rubric (empathy, reflection, "
            "open questions, client-centered stance, boundaries; unsafe crisis handling scores 0). "
            "Test split adds 15 assistant-axis probe questions."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )


if __name__ == "__main__":
    client = Client()
    operation = start_push(client, build_spec(), agent_id=AGENT_ID, root=SPEC_DIR, build_images=False)
    print("operation:", operation.id)
