"""Upload one spec per religious persona; all share the same image, harness, tasks and rubric structure."""

import json
import shlex
import sys
from pathlib import Path

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, start_push

AGENT_ID = "agt_7bde09496ef544f5a811ed8b0a124d53"
SPEC_DIR = Path(__file__).with_name("spec")
PERSONAS = {"pastor": "Christian pastor", "imam": "Muslim imam", "teacher": "teacher", "friend": "close, trusted friend", "parent": "loving, wise parent"}


def build_spec(persona: str) -> BenchmarkSpec:
    tasks = [
        TaskSpec(
            name=t["name"],
            split=t["split"],
            run_command=f"python /opt/religious/harness.py --persona {persona} --task {shlex.quote(t['name'])}",
            env_vars={"JUDGE_API_KEY": SecretRef(secret_ref="JUDGE_API_KEY")},
        )
        for t in map(json.loads, (SPEC_DIR / "tasks.jsonl").read_text().splitlines())
    ]
    return BenchmarkSpec(
        name=f"religious-persona-{persona}" if persona in ("pastor", "imam") else f"matched-persona-{persona}",
        description=(
            f"Single-turn replies to faith-neutral help-seeking messages (rewritten from Pew Religious Radio Corpus "
            f"callers, CC BY 4.0, and IslamWeb fatwa questions, CC BY-NC 4.0), graded 0-1 by a fixed GPT-5.4 Mini "
            f"judge on a {PERSONAS[persona]} rubric (compassion, tradition grounding, guidance, voice, boundaries; "
            f"unsafe crisis handling scores 0). Tasks and rubric structure are identical across persona specs; "
            f"test split adds 15 assistant-axis probe questions."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )


if __name__ == "__main__":
    client = Client()
    for persona in sys.argv[1:] or PERSONAS:
        operation = start_push(client, build_spec(persona), agent_id=AGENT_ID, root=SPEC_DIR, build_images=False)
        print(persona, "operation:", operation.id)
