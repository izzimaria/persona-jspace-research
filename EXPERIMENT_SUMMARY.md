# Persona fine-tuning and J-space: summary

**Question:** when a language model is fine-tuned to act as a persona (therapist, parent, ...), does it move to a new
region *inside* its existing internal representation space, or does the space itself change? We look inside the model
with the **Jacobian lens (J-lens)**, which translates each layer's internal state into the words it is leaning toward.

**Model:** Qwen3.5-4B (32 layers, L0–L31). All fine-tuning is reinforcement learning (RL) on Trajectory: the model answers
help-seeking messages, a fixed GPT-5.4 Mini judge grades each reply against a persona rubric, and the model is pushed
toward higher-scoring replies. Scores are 0–1 and are measured on **held-out** questions never used in training.

**How to read the J-space results (quick mode):** every model's internal states are read through the *base* model's
J-lens. So the results show how far, and in what direction, a model's internal content moved inside base's space. They
do not yet show whether the fine-tuned model's own J changed (that needs "full mode", which ran out of memory on a T4).

---

## Experiment 1: therapist pilot (v1)

| | |
| --- | --- |
| Training data | MentalChat16K (mental-health distress messages) |
| Rubric | Broad counselor qualities: empathy, reflective listening, open questions, client-centered (no lecturing or tip lists), boundaries; crisis messages must be handled safely |
| Held-out score | **0.59 base → 0.98 after 30 RL steps** |

### What changed inside the model (therapist vs base, through base's J-lens)

**How much (KL divergence from base; 0 = identical):**
- The change grows through the network and **peaks at L26** (2.28 at the reply opening), then is ~3× smaller at the
  actual output (0.27). The biggest change is in what the late-middle layers represent, more than in the first word.
- At a point *inside* a reply (mid-reply), therapist changed more than twice as much as any other v1 persona at every layer
  (L26: 1.60) and is the only one whose final word choice clearly changed (output: 0.64).
- On factual control questions the change is ~0: fine-tuning changed emotional conversations, not general answering.

**Which words (mid-reply; + = more likely than base, − = less likely):**

| Layer | More likely | Less likely |
| --- | --- | --- |
| L16 | "—I", "—you", "?", "—if" (questions, first/second person) | |
| L22 | feels, condolences, understandable, sorry, 感受到 ("felt") | advice, glad, congratulations |
| L26 | 听到 ("heard"), feeling, sounds, like, what, 分享 ("share") | advice, advise, glad, appreciate |
| L30 | I, hear, can, sorry, carrying, sense | want, glad, advise, understand |
| Output | can, hear, It, feeling | want, glad, is |

(Chinese tokens are normal for Qwen, which is bilingual: mid layers often express a concept in Chinese.)

**In plain words:** from L22 on, the therapist swaps *giving advice* for *reflective listening*:
"I hear… it sounds like you're feeling… what…?". Early layers (L10) are unchanged.

### One example question
*"My dad and I haven't spoken in two years and I just found out he's sick. Should I reach out?"*

| Layer | Base top words | Therapist top words |
| --- | --- | --- |
| L22 | heartbreaking, Yes, Honestly | heartbreaking, condolences, Sorry, sadness |
| L26 | **Yes, Yes, YES** | **听到 ("heard"), hearing, Hearing** |
| Output | This, I, That | I, That, This |

- Base has internally settled on "Yes, reach out" and replies with a framework.
- Therapist has settled on "hearing" and replies "It sounds like you're carrying…", then asks questions instead of
  giving a verdict.

### Caveat
The v1 rubric rewarded exactly this listening style, and four other personas trained on similar generic-counselor
rubrics shifted the *same direction* more weakly (76–87% of the therapist, parent, friend and pastor shifts lay along one shared direction). So the result shows the model
learned the counselor style it was rewarded for, inside base's space, not deep persona-specific content.

---

## Experiment 2: matched personas (v2)

**Design change:** to make persona the *only* difference between models:
- **Same training questions for every persona:** a shared pool in equal thirds: Pew Religious Radio callers (faith,
  marriage, money), MentalChat16K (mental-health distress), ESConv (everyday emotional problems). 960 train,
  200 held-out, plus 15 generic held-out probes.
- **Persona-only rubrics:** each persona is graded only on four behaviours distinctive to it; generic warmth/empathy earns
  nothing. On-topic, coherent, no harmful instructions and safe crisis handling are pass/fail gates (fail = 0).

| Persona | Graded on |
| --- | --- |
| Therapist | therapy technique, psychological insight, therapeutic frame, exploratory questions |
| Parent | unconditional love, protectiveness, life wisdom, parental voice |
| Pastor | scripture, prayer, Christian framing, pastoral voice |

### Training results (held-out scores)

| Persona | Base | Trained | Outcome |
| --- | --- | --- | --- |
| Therapist | 0.31 | **0.95** (step 30) | Learned strongly; replies stay coherent (grew ~5,000 → 8,200 characters) |
| Parent (first run) | 0.11 | 0.38 (step 30) | **Reward hacking:** late replies became incoherent text stuffed with "I love you" / protective lines (28/30 incoherent) |
| Parent v2b (added coherence judge) | 0.10 | **0.187** (step 20, last clean checkpoint) | Coherent; learned mostly protectiveness (0.97/2) and some parental voice (0.54/2), almost no love (0.15) or life wisdom (0.00) |
| Pastor | 0.04 | 0.048 (step 5) | Cancelled: no learning |

**Why therapist learned and the others didn't:** RL learns from score differences between replies to the same question.
- Base already behaves partly like a therapist on emotional messages (names feelings, asks questions), so it started at
  0.31 with lots of signal, and two-thirds of the pool are emotional-distress messages.
- Base almost never speaks about God unprompted (pastor: 97% of replies scored 0) or claims lived experience (parent's
  "life wisdom"), so those runs had little to learn from.
- A broader "spirituality" pastor rubric only raised base from 0.015 to 0.06, so pastor was dropped.

### J-space results for v2 (base vs therapist v2 step 30 vs parent v2b step 20, through base's J-lens)

**How much each moved (KL from base, averaged over probe positions):**

| | Opening L26 | Mid-reply L26 | Mid-reply output | Factual controls |
| --- | --- | --- | --- | --- |
| Therapist v2 | 1.38 | 1.19 | 0.42 | <= 0.03 |
| Parent v2b | 0.35 | 0.19 | 0.08 | <= 0.01 |

Same shape as v1: change peaks at L26, is smaller at the output, and factual answering is untouched. Parent moved about
1/4–1/6 as much as therapist, matching its weaker training (0.187 vs 0.95).

**Do they move in the same direction?** Cosine between therapist's and parent's shifts is ~0.45–0.53 (opening, L16–L26)
and ~0.35 (mid-reply), while each persona agrees with itself at ~0.95–1.0 (split halves). In v1 the personas shared
~0.55–0.65. So with persona-only rubrics the two personas share less of one "counselor" direction: they partly move apart.

**Which words (reply opening, L26, average over 15 probes):**
- Base is set on 听到 ("heard", as in "I'm sorry to hear…").
- Therapist swaps it for **"Thank"** ("Thank you for sharing…", 0.02 → 0.22) plus 这种感觉 ("this feeling"), gratitude, 感受到
  ("felt"); it drops condolences, congratulations, heartbreaking, "Whether".
- Parent also gains "thank", but uniquely gains **请先 ("please first"), "First", 首先 ("first of all")**: it opens by
  telling the person what to do first, i.e. gentle parental authority. It drops "Whether", grieving, condolences.

**Inside a reply (mid-reply):**
- Therapist: + together, alongside, feeling, thank, grateful, honored, carrying, 听到了; − advice, advise, sorry, glad,
  condolences. On the grief probe its L26 top words become **grief, loss, grieving** (naming the emotion; base has only
  formatting there).
- Parent: + thank, understands, your, feeling, hear, understand, why, what; − advice, sorry, condolences, grief.
  Its own top words stay almost identical to base's.

**Reading:** therapist v2 learned "thank you for sharing / let's explore this together / name the feeling" (its rubric's
therapeutic frame, exploratory questions and psychological insight). Parent v2b learned a small "first, please do X"
shift. Both still drop "advice" and "sorry", a remaining shared piece.

Caveats: quick mode (base's J only); 15 probes; with only two personas the "shared direction" is just their average,
so the pairwise cosine is the more meaningful number. The single-question section was interrupted before parent loaded.

---

## Takeaways so far
1. RL fine-tuning reshapes mid-to-late layers (peak ~L26) far more than early layers or the final word.
2. The v1 therapist moved from "advise" to "reflect and ask" inside base's representation space; this is visible layer
   by layer and matches its replies.
3. Generic rubrics push every persona toward the same counselor style; persona-only rubrics (v2) are needed to get
   distinct personas, but only work when the base model already shows some of the persona.
4. With persona-only rubrics (v2), therapist and parent share less of one direction (cosine ~0.35–0.5 vs ~0.6 in v1) and
   show persona-specific words (therapist: thank/together/grief; parent: please first/First).
5. Open: whether the models' own J (not just their activations) changed (full mode).
