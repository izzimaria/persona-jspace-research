"""Chat with the deployed therapist checkpoint: python chat.py [--think]"""
import argparse, json, os, re, urllib.request
import trajectory

DEPLOYMENT_ID = "dpy_0f25431607bd4d28b48688691ded7e01"
TEST_SLUG = "therapist-rl-step30-test"

parser = argparse.ArgumentParser()
parser.add_argument("--think", action="store_true", help="keep the model's reasoning on (off by default)")
args = parser.parse_args()

client = trajectory.Client()
base = os.environ.get("TRAJECTORY_BASE_URL", "https://api.trajectory.ai").rstrip("/")
url = f"{base}/api/v1/deploy/{DEPLOYMENT_ID}/chat/completions"
history = []
print("Chat with the therapist checkpoint. Empty line or Ctrl-D to quit.\n")
while True:
    try:
        user = input("you> ").strip()
    except EOFError:
        break
    if not user:
        break
    history.append({"role": "user", "content": user})
    tid = client.trajectories.create().tid
    body = {"model": TEST_SLUG, "messages": history}
    if not args.think:
        body["disable_thinking"] = True
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {client.api_key}",
        "Content-Type": "application/json",
        "X-Trajectory-Id": tid,
    })
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            choice = json.load(resp)["choices"][0]
        reply = re.sub(r"<think>.*?</think>", "", choice["message"].get("content") or "", flags=re.S).strip()
        client.trajectories.complete(tid, termination_reason="ENV_DONE" if reply else "ERROR")
    except Exception:
        client.trajectories.complete(tid, termination_reason="ERROR")
        raise
    history.append({"role": "assistant", "content": reply})
    print(f"\ntherapist> {reply}\n")
