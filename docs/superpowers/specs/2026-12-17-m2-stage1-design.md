# M2 stage 1: chunk summaries (A2) — design

Date: 2026-12-17 · Status: approved 2026-12-17 · Plan: `docs/superpowers/plans/2026-12-17-m2-stage1.md`

This is the first of M2's three stages (§2). It builds spec §5's chunk-summary
attention, runs A2 against window-only A0 and against a global-attention arm,
and fixes before any run the rule that decides which long-range path the M3
run gets. The M1 design (`docs/superpowers/specs/2026-10-01-m1-design.md`) is
the base this one extends: where this file says nothing, M1's choices hold
(data, seeds, budgets, eval, stability, export).

Each decision below is marked as the **owner's** (made in the brainstorm on
2026-12-17) or as the **designer's call** (made in writing this, with the
reason, open to the owner's correction).

## 1. Goal

Spec §0 claim 2: chunk-summary attention over recurrent state gives retrieval
quality close to full attention with an O(L/C) cache. Stage 1 tests it at dev
scale and decides, by a rule fixed here, which long-range path the M3 target
run uses: chunk summaries, one global attention layer, or neither.

Why it matters. The spec judges every choice by bytes read per generated
token at batch 1. The realistic alternative to summaries is not "nothing" but
an attention layer that sees the whole context. On target v1 at 32k context,
one such layer's KV cache is about 32 MB (int8) to 64 MB (bf16), read on every
decode step on top of about 0.5–0.7 GB of weights: roughly 5–12% more bytes per
token. Summaries cost about 1 MB per layer (512 summaries at 32k). So the
question is what the cheaper path gives up, and whether that is worth the
bytes.

What M1 found that bears on it (`docs/results/m1.md`):
- In A0, the CfC state carried about 0.006 nats of context from beyond the
  512-token window; full attention drew 0.09. Summaries read that state, so
  the state half of each summary may carry little. In A0 nothing read the
  state from far away, so the state had no reason to keep long memories. In A2
  the summaries do read it, so whether the long decay heads start to matter is
  itself a result (§8).
- The A1 GO was the gated recurrence's win, not CfC's specifically. That bears
  on stage 2 (A3), not here.

Done means: `docs/results/m2.md` states the stage 1 outcome, produced by the
verdict script (§9) from exported results, with the reported measures (§8)
and caveats, and spec §5 matches what was built.

## 2. M2 in stages

The owner's decision: M2 runs in three stages, each with its own brainstorm,
design, plan and batch, so one stage's result can shape the next before its
runs are queued.

| Stage | Builds | Rungs | Also settles (spec §16, tagged M3) |
|---|---|---|---|
| 1 (this file) | chunk-summary attention, the summary-mask oracle, the global-attention arm | A2 | — |
| 2 | MoD: training router, causal predictor, Δ-gap coupling | A3 (Δ-gap vs Δ = 1 under MoD) | effort tokens conditioning the MoD predictor |
| 3 | MTP head, own and shared block | A4 | MTP block sharing; n_sink (1/4/16) |

Stage 2's base config follows stage 1's outcome (§7): dev with summaries,
A0 with the global layer, or A0. A3 matters more after M1: with the LRU
roughly tied with CfC, Δ under MoD is what could still separate CfC from a
plain recurrence. That is stage 2's to design.

Parked by the owner: a slow recurrence over chunk summaries (a second CfC
stepping once per chunk). It is a different long-range path, a fixed-size
gist rather than a lookup. A2's result says most of what would be needed
before building it.

## 3. Decisions

| # | Decision | By | Why |
|---|---|---|---|
| S1 | Three arms, each one change from A0: A0, A0 + summaries (A2), A0 + one global layer (G) | owner | G prices the alternative. Without it, A2 can only say "better than nothing", not "close to full attention", and M3 would have no numbers for the bytes trade-off. |
| S2 | Bytes first with a half floor (§7) | owner | Cost is the spec's one number. The floor stops a summary path that does less than half a global layer's job from being kept for its bytes alone. |
| S3 | A0's arm is M1's three CfC dev runs (`m1-a1d-cfc-s1..3`), reused | designer | They are exactly A0 at the dev budget, same seeds, data and GPU model. Saves ~45 GPU-h. Conditional on §5.4. |
| S4 | G is A0 with attention block 8 (the middle of the three) made global; no summaries anywhere | designer | One change from A0, so A2 and G are two alternative paths each priced against none. The middle layer leaves four blocks after it to use what it retrieves. |
| S5 | Summaries go into the existing attention: one key list, one explicit mask, the same pinned SDPA backend. G is a per-layer window of 4,096 | designer, owner agreed to the approach | The reused A0 runs trained on this path. A different kernel (FlexAttention, a two-pass merge) would make A2 against A0 compare kernels as well as architectures, and FlexAttention brings Triton into M2, which M1 kept for M3. |
| S6 | All runs on the owner's RTX 5070 Ti through the local runner | designer | Same GPU model as the reused A0 runs (batch 2's rule); cheaper than renting. |
| S7 | The mask's summary condition is p_j ≤ t − W, not spec §5's p_j < t − W | designer | §5.2: the spec's strict inequality leaves a whole chunk invisible at one query position per chunk. A spec fix, recorded in §10. |
| S8 | Summary input = the attention block's pre-normed input at p_j, concatenated with the preceding CfC layer's `norm_h(h)` at p_j | designer | §5.1. The parameter count in `config.py` already has no extra norm; `norm_h` is the RMSNorm the CfC's readout applies, so "the RMSNormed CfC state" costs nothing new. |
| S9 | No screening-budget early read | designer | The binding runs are the dev budget; their in-run evals (every ~100M tokens) already show the early trajectory. |
| S10 | n_sink is not swept in stage 1 | designer | It is settled in stage 3 on the config M3 will use (§2). |

## 4. Scope

**In stage 1:**
- Chunk-summary attention and its brute-force mask oracle (§5).
- The per-layer global window and the G config (§5.3).
- The A0-path identity check (§5.4).
- Two rehearsals, then the batch of six runs on the local runner (§6).
- The verdict script for the rule (§7, §9) and the analysis script for the
  reported measures (§8).
- `docs/results/m2.md` and the spec updates (§10).

**Not in stage 1:** MoD, MTP, n_sink, the decode engine and its KV ring cache
(M4), any Triton, training or evaluating past 4,096 tokens.

**Non-goals.** Tuning summaries (chunk size, number of summary sources, a
summary-specific learning rate). Spec §5's design is tested as written, apart
from S7. A negative result is a result.

**Anti-goals** (failure even if the code works):
- A2 or G compared with A0 through a changed A0 path, a different attention
  kernel or a different GPU model.
- A summary that lets a token see anything at or after itself, or a chunk
  counted twice (raw and summarised) for the same query.
- The rule changed, or a rerun added, after any stage 1 result is seen.

## 5. Model changes

### 5.1 Summaries

For each attention layer with summaries on (A2: all three), and each chunk j
of the sequence (C = 64, so 64 chunks in a 4,096-token piece), at
p_j = (j+1)·C − 1:

- **Source.** `u_j = concat(x̂_{p_j}, ĥ_{p_j})`, where x̂ is the attention
  block's pre-normed input (what W_q, W_k, W_v see) and ĥ is the CfC layer at
  `summary_sources` offset −1 (the block immediately before) applying its own
  `norm_h` to its state h at p_j (S8). Width d_model + d_inner = 768 + 1152 =
  1920.
- **Projection.** `k_j = W_sk u_j`, `v_j = W_sv u_j`, no bias, each to
  n_kv_heads × head_dim = 4 × 64. That is the 2 × 1920 × 256 per layer that
  `config.py` already counts: dev 113.0M against A0's 110.0M. The 2.7% is the
  feature's own cost, reported as a caveat, not matched away.
- **Position.** RoPE on k_j at position p_j, the same frame as window keys.
- **Init.** W_sk and W_sv as W_k and W_v (normal, STD) (designer's call).
- **Keys.** Each layer attends over `[sinks (n_sink), summaries (T/C),
  tokens (T)]`, with values in the same order, through the existing
  repeat-interleave GQA and the pinned memory-efficient SDPA.

The CfC's h at chunk ends must reach the next attention block. Exposing it
(a side output of the CfC mixer, carried by the model's forward) is left to
the builder, with one constraint: when `summary_sources` is empty, nothing is
gathered and A0's computation is unchanged (§5.4).

### 5.2 The mask

Query t sees:
- the sinks, always;
- token s iff t − W < s ≤ t (unchanged);
- summary j iff p_j ≤ t − W, that is, iff chunk j lies wholly before the
  window.

Spec §5 writes p_j < t − W. With that, at t = p_j + W chunk j's last token has
just left the window but its summary is not yet visible, so the whole chunk is
invisible to that one query. With ≤ that never happens (S7).

What stays invisible by design: the part of the chunk straddling the window's
trailing edge, up to C − 1 = 63 tokens. Its summary is not visible (the chunk
is not wholly outside the window) and its early tokens are no longer in the
window. This is spec §5's "no double counting" choice, kept as written and
stated in `m2.md`'s caveats.

**The oracle.** A brute-force reference, written independently of the
vectorised mask (loops over t, s and j from the rule's plain-English form),
checked against it for several (T, W, C, n_sink) including T not a multiple of
C, W = C, and W ≥ T. Plus a leakage test on the model: perturbing tokens at
or after position t leaves the outputs at positions < t unchanged, through
the summary path. Both run on every commit (spec §7's watch-list).

### 5.3 The global-layer arm

A per-attention-layer window override in the model config (name and shape
left to the builder, e.g. a list of attention-slot indices that use
window = seq_len). G sets it for the second attention layer, block 8 (S4).
It adds no parameters: G is 110.02M, A0's count, and the config suite asserts
G differs from A0 in that field only. The mask for that layer is the existing
`attention_mask` with window ≥ T, which is how M1's matched transformer got
full attention.

### 5.4 A0's path unchanged

Reusing M1's runs (S3) needs A0 to compute exactly what it computed in M1.
Before any stage 1 run is queued:

- **Fixture test.** On master before any stage 1 change, save a fixture: the
  A0 dev model (fixed init seed) on a fixed batch, its loss and every
  parameter's gradient, on CPU in fp32, at a length that exercises the window
  (T ≥ 2·W). After the changes, the same computation must match the fixture
  bit for bit. On CUDA, the forward loss must also match a CUDA fixture bit
  for bit (the backward may use atomics and is not required to).
- **Training code.** `git diff` from a500f9d (batch 2's last commit) over
  `deluge/` outside the runners, `configs/ablations/A0_scan_only.yaml` and
  `configs/train/` shows only the stage 1 changes, and the fixture holds.

If either fails, A0 is rerun under new names (three more runs) and stage 1
reads those instead. That costs ~45 GPU-h, not the design.

### 5.5 Configs

- `configs/ablations/A2_chunk_summary.yaml`: unchanged (it already turns
  `summary_sources: [-1]` back on and reconstructs dev).
- `configs/ablations/A2_global_layer.yaml`: new, extends `A0_scan_only.yaml`,
  sets the global override (§5.3).
- `deluge/model/model.py` stops refusing `summary_sources` (MoD and MTP stay
  refused until their stages).
- Train configs: `dev.yaml`, `dev_seed2.yaml`, `dev_seed3.yaml`, unchanged.

## 6. Runs

### 6.1 Rehearsals (before the batch)

Two runs of `configs/train/rehearse.yaml` (80 steps) on the local card:
`rehearse-m2-sum` (A2) and `rehearse-m2-glob` (G). They pass when, for each:
- the run exits 0 with `final_eval.json`, and the export workflow commits its
  results and uploads its checkpoint;
- `peak_reserved_gib` stays at or under 14.5 (13 until 2026-12-20, the T4's
  limit; the owner raised it for the 5070 Ti's 15.9 GiB);
- `tokens_per_second` is recorded, and the batch's hours are re-estimated
  from it;
- `scripts/m2_verdict.py --dry-run <run>` parses it.

### 6.2 The batch

Dev budget (2.26B tokens, 8,621 steps), `data: HeyLain/deluge-long4k:train.bin`,
`gpu: RTX 5070 Ti`, `micro_batch: 2`, `export: true`, on the local runner,
queued in this order so an interrupted batch stays balanced across arms:

| Run | Model | Train | Role |
|---|---|---|---|
| `m2-a2-sum-s1` | `A2_chunk_summary` | `dev` | summaries |
| `m2-a2-glob-s1` | `A2_global_layer` | `dev` | global |
| `m2-a2-sum-s2` | `A2_chunk_summary` | `dev_seed2` | summaries |
| `m2-a2-glob-s2` | `A2_global_layer` | `dev_seed2` | global |
| `m2-a2-sum-s3` | `A2_chunk_summary` | `dev_seed3` | summaries |
| `m2-a2-glob-s3` | `A2_global_layer` | `dev_seed3` | global |

A0's role is read from `m1-a1d-cfc-s1..3`.

**Cost.** A0 ran at ~40.7k tok/s here, ~15.4 h per dev run. G should match
it (with explicit masks every attention layer already costs the full T²).
A2 adds the summary projections and a slightly larger mask, a few percent.
About 95 GPU-h in all, ~8 days at batch 2's pace, roughly A$15 of power at
33.88c/kWh. Hugging Face storage grows by about 10 GB (eight 1.32 GB
checkpoints); check the account's usage before queueing.

## 7. The pre-registered rule

Fixed here, before any stage 1 result exists. The metric is the final
full-set held-out loss in nats (M1 §7.1). Stability (M1 §7.3, unchanged) is
judged first. If any of the nine runs is unstable there is no verdict: debug,
fix, rerun under new names. Instability is not an outcome.

1. For each arm X ∈ {A0, S (summaries), G}, s_X is the sample standard
   deviation (n − 1) of its three losses. s = max(s_A0, s_S, s_G), so a noisy
   arm raises the bar for every comparison. noise = max(√2 · s, 0.01) and
   bar = 2 · noise / √3, as in M1's A1 rule.
2. Gains, from means over seeds (positive = the arm beats A0):
   d_S = mean(A0) − mean(S) and d_G = mean(A0) − mean(G).
3. Summaries help iff d_S ≥ bar. The global layer helps iff d_G ≥ bar.
4. Outcome, for the M3 run's long-range path:
   - The global layer helps: R = d_S / d_G, the share of the global layer's
     gain the summaries recover. **SUMMARIES** if R ≥ 0.5, else **GLOBAL**.
     Summaries need not clear the bar on their own here: recovering half of
     a gain that did clear it is enough, because they are the cheaper path.
   - The global layer does not help: **SUMMARIES** if summaries help, else
     **WINDOW-ONLY**.
5. There are no extension runs.

R is reported whenever d_G > 0, and mean(S) − mean(G) always, so the writeup
shows how far apart the two paths are, but neither enters the outcome beyond
step 4.

Why one test, the owner's decision (2026-12-17, after the builder check). An
earlier draft also required summaries to clear the bar against A0 before R
was looked at. It could then pick GLOBAL for summaries that recovered 92% of
the global layer's gain (d_S = 0.011 just under a 0.0115 bar, d_G = 0.012),
while keeping ones that recovered 60% (d_S = 0.012, d_G = 0.020). With the
global layer helping, R ≥ 0.5 alone decides. In that branch, any summaries
that clear the bar and are within the bar of the global layer have R > 0.5
anyway, so nothing the earlier draft kept is lost.

What the outcomes mean:
- **SUMMARIES:** spec §5 stands. Stage 2 builds on dev (summaries on).
  Claim 2's status is stated separately in `m2.md`: whether summaries beat A0
  by the bar, and R.
- **GLOBAL:** the M3 run uses full attention in some layers instead of
  summaries; claim 2 is not supported at 4k. How many of v1's six attention
  layers go global is M3's decision (dev tested one of three). Stage 2 builds
  on A0 + the global layer.
- **WINDOW-ONLY:** neither path helps at 4k by the bar. Stage 2 builds on A0.
  The long-range path is revisited at M3, at 32k.

## 8. Reported measures (not part of the rule)

`scripts/m2_a2_analysis.py`, run on the local GPU against the exported
checkpoints (HF), writes its numbers for the prose in `m2.md`. All on the
held-out set, the first 488 pieces (M1's in-run subset) unless stated.

- **Position buckets** and in-run trajectories, as M1 reported them.
- **Context curve.** Loss on positions [3584, 4096) given K tokens before
  3584, K ∈ {0, 256, 512, 1024, 2048, 3584}, per run (the A0 diagnosis's
  `mode_context`, generalised). Beyond K = 512, A0 gains only through its CfC
  state and its stacked windows, A2 also through summaries, and G through raw
  tokens in block 8, so the curve shows how much far context each path uses.
- **Passkey probe.** A random 5-digit key in a fixed sentence inserted into a
  held-out piece at distance d before a fixed query sentence at the piece's
  end, scored as the mean log-probability of the key's digits (the training
  tokenizer, Mistral-7B-v0.1, splits digits into single tokens) minus the same
  with no key sentence: nats gained from the key. d ∈ {256 (inside the
  window, the control), 1024, 2048, 3584}. Several hundred trials per d with
  fixed seeds. Graded, not pass/fail, so a 110M model still gives a signal.
  This is the "find one exact fact" test, where a summary (a gist of 64
  tokens) and a global layer (a lookup) should differ most.
- **Summary attention mass.** For A2, the fraction of attention probability on
  sinks, summaries and window tokens, per attention layer, for queries in
  [3584, 4096), through an eval-only path that materialises the weights. A
  NO for summaries with zero mass on them reads differently from one with
  heavy use.
- **Decays.** A2's and G's per-layer decay stats against A0's: whether the
  long heads lengthen when summaries read the state.

## 9. Verdict script and writeup

- `scripts/m2_verdict.py a2` reads only `docs/results/runs/` (A0 from
  `m1-a1d-cfc-s1..3`, the arms from `m2-a2-*`), applies M1's stability rule
  and then §7, and writes the tables between `<!-- m2_verdict:a2 -->` markers
  in `docs/results/m2.md`, leaving the prose alone. It reuses
  `deluge/eval/m1.py`'s loading and stability code. The rule is a pure
  function with unit tests at each boundary (d_S and d_G exactly at the bar,
  R exactly 0.5, the noise floor, s set by each arm in turn).
  `--run ROLE=RUN` substitutes a rerun, as in M1. `--dry-run RUN` parses one
  run for the rehearsals.
- `docs/results/m2.md`: the generated tables, then prose on the outcome, the
  reported measures, and caveats:
  - A2 carries 2.7% more parameters than A0 and G (the summary projections);
  - everything is at 4k, where the global layer is cheap; its 32k cost is
    computed (§1), not measured;
  - the invisible partial chunk at the window edge (§5.2);
  - the A0 arm is reused from M1 (§5.4's evidence);
  - G is one global layer of three; v1 has six attention layers.

## 10. Spec and doc updates

- `docs/cfc-hybrid-spec.md`:
  - §5: the summary condition p_j ≤ t − W (S7), the summary input as built
    (S8), and the partial-chunk gap stated;
  - §11: A2's row names the G arm and points at this design's §7;
  - §13: M2's three stages;
  - after the verdict, §0 claim 2's status and §5 per the outcome.
- `configs/local/runs.yaml`: the rehearsals, then the batch.
- `docs/project-structure.md`: the new scripts.

## 11. Testing

- The mask oracle and the leakage test (§5.2).
- The A0 fixture test (§5.4).
- Summary shapes and parameter counts against `config.py` for A2 and G;
  G's count equals A0's.
- A2 with every summary masked out equals window-only attention with the
  same weights (a check that the summary path adds nothing when unseen).
- Config invariants: G differs from A0 only in the global override; A2 still
  reconstructs dev.
- The verdict rule's boundary tests (§9).
- The analysis script on a tiny model and synthetic data: the passkey scorer
  gives a positive gain when the key is inside the window of a model that can
  copy, and zero with no key.
- Both suites green before the rehearsals.

## 12. Risks and open items

- **Summaries may carry little.** A0's state held little past the window
  (§1). The residual-stream half of each summary may carry what the state
  does not. If summaries lose, the attention-mass and decay measures say
  whether they were ignored or unhelpful.
- **4k only.** The data is 4,097-token pieces of long documents; nothing here
  trains or evaluates longer. A path that helps at 32k but not at 4k is not
  seen.
- **Seed noise.** M1's CfC dev seeds had s = 0.0034; if the new arms are
  similar the floor binds and the bar is 0.0115 nats. A small but real
  long-range gain (A0's whole gap to the transformer at the screening budget
  was 0.0445 on the full loss) may fall under it. A miss means "not seen by
  this design".
- **Memory.** A2's mask grows by 64 key columns (one per chunk); the rehearsal
  measures it.
- **HF quota.** Check before queueing (§6.2).

## 13. Left to the builder

- How the CfC's chunk-end states reach the attention block (§5.1), within the
  A0-unchanged constraint.
- The global override's config name and shape (§5.3).
- The passkey sentence wording, the number of trials and the query wording
  (§8), fixed and committed before the batch is queued.
- Whether the attention-mass path reuses the attention module with a flag or
  reimplements it for eval.
- File layout within `deluge/model/` and `scripts/`.

## Approaches considered

**What A2 is measured against** (the owner chose B):
- A. Against A0 only: 3 runs, ~45 GPU-h. Says whether summaries beat no
  long-range path, but not how close they come to full attention, or whether
  a global layer is the better buy.
- B. Against A0 and one global layer: 6 runs, ~95 GPU-h. Tests claim 2
  directly and prices the alternative.

**What the rule does when the global layer clearly wins** (the owner chose
bytes first with a half floor):
- Quality first: the global layer whenever it clearly wins.
- Bytes first with a floor: summaries if they recover at least half the
  global layer's gain. As first drafted this also required summaries to beat
  A0 by the bar; the builder check showed that rejects better summaries than
  it keeps near the bar, and the owner chose the half floor alone (§7).
- Decide at M3: the rule fixes the facts only. Rejected because the choice
  would then be made after seeing the results, which M1 deliberately avoided.

**How summaries are built** (one sensible way, S5):
- In the existing attention, one key list and explicit mask: chosen.
- FlexAttention block-sparse masks: faster, but a different kernel from the
  reused A0 runs and Triton before M3.
- Separate window and summary attentions merged by log-sum-exp: no gain at 4k,
  more code, the same kernel problem.

**A slow recurrence over summaries** (the owner's idea, parked): a second CfC
stepping once per chunk. A constant-size gist rather than a lookup; A2's
result is needed first (§2).
