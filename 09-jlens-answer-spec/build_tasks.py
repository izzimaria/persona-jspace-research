"""Build spec/tasks.jsonl from the repo's answer-graded prompt sets."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("spec") / "tasks.jsonl"


def load(path):
    return json.loads((ROOT / path).read_text())


def build():
    tasks = []
    for slug in ("multihop", "order-ops", "multilingual"):
        for item in load(f"data/evaluations/lens-eval-{slug}.json")["items"]:
            tasks.append(
                {
                    "name": f"lens-eval-{slug}--{item['name']}",
                    "source": f"lens-eval-{slug}",
                    "prompt": item["prompt"],
                    "answer": item["target"],
                }
            )
    for item in load("data/experiments/probe-swap.json")["items"]:
        tasks.append(
            {
                "name": f"probe-swap--{item['name']}",
                "source": "probe-swap",
                "prompt": item["prompt"],
                "answer": item["answer"],
            }
        )
    for category in load("data/experiments/flexible-generalization.json")["categories"]:
        for func in category["funcs"]:
            for arg in category["args"]:
                tasks.append(
                    {
                        "name": f"flexible-generalization--{category['name']}-{func['name']}-{arg}",
                        "source": "flexible-generalization",
                        "prompt": func["template"].format(arg=arg),
                        "answer": func["answers"][arg],
                    }
                )
    names = [t["name"] for t in tasks]
    assert len(names) == len(set(names)), "duplicate task names"
    OUT.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    return tasks


if __name__ == "__main__":
    print(len(build()), "tasks written to", OUT)
