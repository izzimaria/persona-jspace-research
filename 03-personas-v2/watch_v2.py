import time
from trajectory import Client
c = Client()
RUNS = {"therapist": ("evr_69fa8bf16ad54d0d940211724f77a065", "trn_b19b8291ca7d45efbf09aa6c21339b77"),
        "pastor": ("evr_2b976e9d47104207b8da837a4ed9cfc0", "trn_e5901c252cde4fb28c11fbdce11a26d4"),
        "parent": ("evr_5e596ab91b8b41c4b2bebae6b1a383cb", "trn_61e25d8f152c43559360403393d43334")}
DONE = ("completed", "succeeded", "failed", "cancelled", "canceled", "error")
while True:
    alldone = True
    for p, (ev, tr) in RUNS.items():
        try:
            e = c.evals.runs.progress(ev); r = c.rl.runs.retrieve(tr); pr = c.rl.runs.progress(tr)
            val = [(v.step, round(v.held_out_reward, 3)) for v in c.rl.rewards.list_held_out_rewards(tr) if v.held_out_reward is not None]
            hist = [(h.step, round(h.avg_reward, 3)) for h in c.rl.rewards.list_history(tr)][-3:]
            print(time.strftime("%H:%M"), p, "eval", e.status, "rl", r.status, pr.completed_steps, "/", pr.total_steps, "train", hist, "val", val, flush=True)
            alldone &= str(e.status).lower() in DONE and str(r.status).lower() in DONE
        except Exception as ex:
            print(p, "err", str(ex)[:150], flush=True); alldone = False
    if alldone: break
    time.sleep(300)
print("ALL DONE", flush=True)
