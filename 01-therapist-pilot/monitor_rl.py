import sys, time, trajectory
c = trajectory.Client()
rid = sys.argv[1]
r = c.rl.runs.retrieve(rid); p = c.rl.runs.progress(rid)
print("status", r.status, "steps", p.completed_steps, "/", p.total_steps, "failure", getattr(r, "failure", None))
try:
    for pt in c.rl.rewards.list_history(rid): print("train", pt.step, round(pt.avg_reward, 3))
except Exception as e: print("hist err", e)
try:
    for pt in c.rl.rewards.list_held_out_rewards(rid):
        print("val", pt.step, pt.held_out_reward, pt.round_completed, pt.completed_samples, pt.expected_samples)
except Exception as e: print("val err", e)
try:
    for s in c.rl.runs.list_step_summaries(rid).items:
        print("stepsum", s.step, "nosig", s.no_signal_groups, "used", s.used_groups, "pending", s.pending_groups)
except Exception as e: print("sum err", e)
print({k: v for k, v in p.model_dump().items() if not isinstance(v, (list, dict))})
