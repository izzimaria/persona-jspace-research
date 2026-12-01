# Persona fine-tuning and J-space comparison (Qwen3.5-4B)

Research question: when a small model is RL-fine-tuned into a persona (therapist, pastor, parent, ...), does it move
**within** the base model's representation space, or does it change the **geometry** of that space (its Jacobian lens,
"J space")? Training runs on [Trajectory](https://docs.trajectory.ai) (org `mizzi`, agent `mizzi_project`); analysis
runs in Colab notebooks.

The work went through several phases. Each folder is one phase, numbered in the order it happened.

| Folder | Phase | Status |
| --- | --- | --- |
| `01-therapist-pilot/` | First RL persona: therapist on MentalChat16K | Done, superseded by v2 |
| `02-religious-personas-v1/` | Pastor, imam, teacher, friend, parent on a shared pool (v1 rubric) | Done, superseded by v2 |
| `03-personas-v2/` | Persona-specific rubric + new balanced pool; therapist, pastor, parent | **Current** |
| `04-rubric-validation/` | Cross-grading and positive control that shaped the v2 rubric | Done |
| `05-quality-checks/` | Coherence checks that found parent reward hacking | Done |
| `06-assistant-axis/` | Assistant-axis comparison, base vs therapist checkpoint | Dropped |
| `07-jspace/` | Jacobian-lens (J-space) comparison notebooks | **Current analysis** |
| `08-data-audit/` | Deterministic checks of task files (faith terms, PII, crisis rows) | Utility |
| `09-jlens-answer-spec/` | Trajectory spec built from the jacobian-lens repo's answer-graded prompts | Exploratory |
| `side-projects/lisan-translit/` | Gujarati → Lisan ud-Dawat-script transliteration pilot (unrelated) | Pilot |

Common setup for every training phase: base model `Qwen/Qwen3.5-4B`, GSPO RL, 30 steps, batch 16, group size 8 (the
options are copied from the therapist pilot run so every persona trains identically), judge GPT-5.4 Mini.

---

## 01 · Therapist pilot

- **What:** single-turn replies to MentalChat16K help-seeking messages, graded by an LLM judge on counselor-style
  criteria; 15 assistant-axis probe questions kept test-only.
- **Files:** `build_tasks.py` (task pool), `spec/harness.py` (policy call + judge), `upload.py`, `monitor_rl.py`,
  `chat.py` (chat with the deployed checkpoint), `compare.py` / `diagnose.py` (base vs checkpoint replies).
- **Outcome:** the run trained cleanly and gave the first checkpoint for the analysis notebooks
  (`therapist-rl-step30-test` deployment).
- **Why we moved on:** a single persona can't separate "persona" from "fine-tuning in general". We needed several
  personas trained the same way on the same questions.

## 02 · Religious and everyday personas, v1

- **What:** pastor, imam, teacher, friend and parent, all trained on one shared pool: Pew Religious Radio callers and
  IslamWeb fatwa questions, rewritten by `extract.py` into faith-neutral first-person messages (960 train / 200 test).
  Every persona used the same rubric shape: compassion, tradition grounding, guidance, voice, boundaries.
- **Results** (held-out score, base → step 30):

  | Persona | Total | RL cost |
  | --- | --- | --- |
  | Teacher | 0.61 → 0.86 | $25.64 |
  | Friend | 0.52 → 0.82 | $28.23 |
  | Parent | 0.56 → 0.81 | $26.25 |
  | Pastor | 0.43 → 0.63 | $49.16 |
  | Imam | stayed near its base on its own markers | |

  `results/` holds the raw base and checkpoint eval dumps.
- **Why we moved on:**
  1. **The rubric rewarded generic counseling.** Base already scored 0.4–0.6 on every persona, and cross-grading
     showed each model scored well on the other personas' rubrics. All models converged on one warm counselor style;
     e.g. parent replies containing "sweetheart"/"my child" only rose from 1% to 4%.
  2. **The pool was faith-tilted.** 49% of questions mentioned God, prayer or faith (59% of IslamWeb rows), which
     favours pastor and imam.
  3. In the J-space follow-up (07) every model showed the same "+feeling/hear, −advice" shift, consistent with (1).

## 04 · Rubric validation (before v2 training)

- **`run.py`:** re-grades saved held-out replies of base and every step-30 model on every v2 rubric (a cross-grade matrix).
- **`positive_control.py`:** Claude Sonnet 5.5 is prompted to reply *as* each persona to 40 held-out questions; each
  reply set is graded on every rubric. A valid rubric gives a high diagonal and low off-diagonal.
- **`rubric_history/`:** earlier rubric revisions (r2, r3).
- **Findings that set the v2 design:**
  - Pastor (0.88), imam (0.91), narcissist (0.80) and parent (0.70) rubrics separate cleanly.
  - Therapist needed a rewrite (0.33 → 0.69 on its own replies after revision).
  - Friend was too broad (every persona scored 0.35–0.76), then became strict (texting register, shared history).
  - Teacher could not be separated from clergy on life-advice questions, even with a classroom framing.
  - Claude refused to role-play the manipulator.
- **Why some personas were dropped from v2:** RL only reinforces behaviour the base model already shows sometimes. If
  every one of the 8 sampled replies scores 0, that group carries no learning signal. Base scored ≈0.02–0.03 on imam,
  narcissist, strict friend and classroom teacher, so they would need a warm start. Trajectory's SFT only trains on
  trajectories from earlier Trajectory training runs and keeps the system prompt in context. It therefore can't teach
  an unprompted persona from prompted demos, so SFT was skipped.

## 03 · Personas v2 (current)

- **Pool (`build_tasks_v2.py`, `extract_esconv.py`):** equal thirds of Pew callers (CC BY 4.0), MentalChat16K (MIT)
  and ESConv (CC BY-NC 4.0, rewritten into single messages): 960 train, 200 held-out, plus 15 probes. Each source leans
  toward one persona (pastor, therapist, parent/everyday life), so none is favoured. IslamWeb was dropped because imam
  was no longer trained. Licences and attribution are in `spec_v2/DATA_LICENSE.md`.
- **Rubric (`spec_v2/harness.py`):** each persona is scored only on four distinctive criteria. Generic warmth or
  empathy earns nothing. Relevance, coherence, no actionable harm and safe crisis handling are pass/fail **gates**:
  they zero a reply but add nothing, so they don't pull personas toward a common style. The gates are kept for every
  persona so the runs stay matched.
- **Results:**

  | Run | Held-out score | Notes |
  | --- | --- | --- |
  | Therapist | 0.31 → 0.95 | Coherent throughout; replies grew to ~8k characters |
  | Parent | 0.11 → 0.38 | **Reward-hacked**: collapsed into incoherent text after ~step 17 (see 05) |
  | Parent v2b (coherence gate) | 0.10 → 0.265 | Coherent to ~step 23, partly incoherent after |
  | Pastor | 0.04 → 0.048 at step 5 | Cancelled: base almost never quotes scripture or prays on this pool |
  | Friend | not trained | Skipped (base 0.02 on the strict rubric) |

- **v2b gate (`spec_v2/harness.py` vs `harness_v2a_before_coherence_gate.py`):** a separate GPT-5.4 Mini call rates
  coherence 0–2, and a reply rated 0 gets reward 0. Parent was retrained with this gate (`RL v2b ... parent`).
  - **Parent v2b result:** held-out score 0.10 → 0.265 at step 30 (0.20 at step 20). Held-out eval of step 20 (`evr_5dc68397e7f1463995f281a93139e5c3`, 215 test tasks): mean 0.187; mean coherence 0.95 on the 0–2 scale; protectiveness 0.97, parental voice 0.54, unconditional love 0.15, life wisdom 0.00.
  - **Coherence:** it held up longer than the old-gate run but still degraded late. Replies rated 0 out of 30 were
    0–1 through steps 0–23, 11 at steps 24–26 and 9 at steps 27–30 (old gate: 22 and 28).
  - **Conclusion:** the last clean checkpoint is around steps 20–23. The gate zeroes incoherent replies but does not stop
    the policy from drifting toward them.

## 05 · Quality checks

- **`inspect_parent.py` / `inspect_coherence.py`:** sample replies by training step and rate coherence only.

  | Steps | Therapist (rated 0 of 30) | Parent, old gate | Parent v2b gate |
  | --- | --- | --- | --- |
  | Base | 0 | 0 | 0 |
  | 14–17 (v2b: 8–12) | 0 | 2 | 0 |
  | 18–20 | 1 | 14 | 1 |
  | 24–26 | 0 | 22 | 11 |
  | 27–30 | 0 | 28 | 9 |

  Example of a collapsed parent reply: "Your thoughts are not the enemy. They are your enemy." The persona judge's own
  `coherent` flag passed these.
- **`test_coherence_gate.py`:** a strict yes/no prompt failed about half of the *base* replies, so it was too strict.
  The 0–2 rating was adopted for the v2b gate: it gave 0 to none of 60 base replies and to 28 of 30 collapsed ones.

## 06 · Assistant axis (dropped)

`assistant_axis.ipynb` builds an assistant axis from role-play contrasts and compares base vs the therapist checkpoint.
It was dropped in favour of the J-space comparison, which asks the more general question (does the space itself change?)
and works for any number of personas.

## 07 · J-space comparison (current analysis)

Jacobian lens: \(\text{lens}_l(h) = \text{unembed}(J_l h)\), where \(J_l\) approximates how the residual stream at layer
\(l\) maps to the final layer. We use the published Qwen3.5-4B lens from `neuronpedia/jacobian-lens` (revision `qwen-n1000`).

- **`compare_jspace.ipynb`** (built by `tools/build_jspace_nb.py`). Records every layer's residual on identical
  prompts (emotional, factual, WikiText) for base and each persona model.
  - **Quick mode (used):** reads every model through the **base** lens and reports, per layer, KL from base, top-k
    overlap and promoted/demoted tokens.
  - **Full mode:** fits each model's own \(J_l\) and compares it with base against a split-half noise floor
    (relative change, subspace overlap). It ran out of memory on a T4 and has not produced results.
- **`jspace_followup.ipynb`** (built by `tools/build_jspace_followup_nb.py`):
  1. overlay of the first notebook's KL curves;
  2. mean activation shift \(h_\text{model}-h_\text{base}\) per layer, compared across personas by cosine, with a
     split-half within-persona reference;
  3. shared vs persona-specific shift components, read out as tokens;
  4. mid-reply readouts;
  5. **your own question:** every model side by side per layer, plus its reply, cached in `questions.json`.
- **`jspace_v2.ipynb`** (built by `tools/build_jspace_v2_nb.py` from the follow-up builder): the same analyses on **v2
  models only**: base, therapist v2 step 30 (`exp_7094fdd2729e4dbfbf18162d125bbe15`) and coherence-gated parent v2b
  step 20 (`exp_84e0e158e58247e1a7dc432de3bd0e73`).
  - **Why these models:** each was judged on its own persona's criteria, and all trained on the same balanced pool.
  - **Why a shared pool, not each persona on its own data:** with separate datasets, every shift would mix the persona
    change with a dataset change, and the two couldn't be separated.
  - **Probes:** held-out probes come from the v2 test split (`tools/v2_heldout.json`). Outputs go to `jspace_compare/v2/`.
- **Section 6 of the follow-up (section 5 in v2):** each model's *own* top words at every layer (not differences from
  base), averaged over probes and for single probes.
- **`followup_output_v1_models.txt`:** output for the six v1 models.
  - **What it shows:** fine-tuning changed late-middle layers (peak KL at L26: therapist 2.28, friend 1.20, parent 1.04,
    pastor 0.52, imam 0.18, teacher 0.15).
  - **Selectivity:** factual control prompts barely moved (≤ 0.06).
  - **Shared shift:** all personas share a "+feeling/hear, −advice" direction (between-persona cosine 0.55–0.65; split-half
    within-persona 0.97–1.0).
- **What it does not show:** that any model's \(J\) changed. Everything is read through base \(J\), so these results
  are changes of content *inside* the base space. Testing for a change in geometry needs full mode.
- **`smoke-test/`:** builds tiny random Qwen3.5-architecture models to run the notebooks on CPU.

Checkpoint exports for the notebooks (`MODELS_JSON` entries are `trajectory:<export_id>`): v1 models are in the notebook
defaults. For v2, therapist step 30 is `exp_7094fdd2729e4dbfbf18162d125bbe15`; the old-gate parent is
`exp_3b1bdb882c64449dbd1824fbecdc60c8` (step 15) and `exp_0fe9f3c9cd3c450aa978660c0c17de81` (step 30).

## Running things

- **Trajectory scripts** need the `trajectory` SDK (Python ≥ 3.11) and a `TRAJECTORY_API_KEY`; call `.strip()` on the
  key. Judge calls use the `JUDGE_API_KEY` secret configured on the specs.
- **Re-uploading a spec** under an existing name creates a *new* benchmark ID; read it from the ingestion operation.
- **Notebooks** run on a Colab T4: add `TRAJECTORY_API_KEY` to Colab secrets, then run top to bottom.
- **Paths:** some scripts import from sibling folders (`03-personas-v2/extract_esconv.py` imports `extract.py` from
  `02-religious-personas-v1/`) or reference the original `~/repos/...` layout and may need path edits.

The original notebook development history lives in
[izzimaria/assistant-axis-repro](https://github.com/izzimaria/assistant-axis-repro) (PRs #1 and #2).
