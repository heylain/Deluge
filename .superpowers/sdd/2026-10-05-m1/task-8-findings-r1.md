# Task 8 — fix round 1: the open finding and the controller's ruling

## The finding (verbatim from the task review of a9f8945..0d5d814)

1. **`tests/test_model.py:47-58` (plan-mandated): the uniform-loss check misses the bugs it names, and nothing in the suite covers out_std.**
   - Lines 51-52 say a miss means "a gate that starts closed, a residual branch that starts too loud". On A0, using the test's own computation (expected 10.527, tolerance 0.3):

     | Injected bug | Loss | Result |
     |---|---|---|
     | `out_std = STD` | 10.433 | PASS |
     | `out_std × 10` | 10.434 | PASS |
     | every `b_g = 0` (gates fully closed) | 10.483 | PASS |
     | final norm removed | 10.361 | PASS |
     | all output projections zeroed | 15.347 | FAIL |

   - Why: the final RMSNorm fixes the logit SD at STD·√d_model, however large the residual stream is. The check can only see a stream dominated by the input embedding, or non-finite values.
   - `grep 'output_std\|out_std\|W_down' tests/` finds nothing. So spec §4.4's depth scaling is untested at both the mixer and the model level: dropping `out_std` at `model.py:41-43`, or in any mixer, would pass the whole suite.
   - The commit message and the report both treat "starts at the uniform loss" as init evidence.
   - Fix: add an assertion on the built model. For each arm, every `mixer.W_out`/`mixer.W_o`/`ffn.W_down` weight, exactly `2 * cfg.n_blocks` of them, should have std ≈ `output_std(cfg.n_blocks)` (within 3% relative). This can go inside the uniform-loss test, which already builds the four 110M arms. Then rewrite the comment to say what the loss check really detects.

(The reviewer's measurement scripts: /tmp/claude-1000/-home-LAIN-dev-Deluge/04d24ee4-d7cc-4c33-bfa9-24b712e42790/scratchpad/check_init.py, args `stds` or `canary <variants>`.)

## The controller's ruling (binding for this fix)

Accepted. Spec §4.4 sets the residual-branch output std to 0.02/√(2·n_blocks); no test pins it,
and the plan's comment claims the loss check catches bugs it does not catch.

What the fix must do:

1. **Pin the depth-scaled std on the built model, for all four arms.** Every residual-branch
   output projection — the mixer's `W_out` (CfC, LRU, gated conv) or `W_o` (attention) and the
   FFN's `W_down` — must number exactly `2 * cfg.n_blocks`, and each weight's std must be within
   3% (relative) of `output_std(cfg.n_blocks)`. Assert the count too, so a renamed or missing
   projection cannot make the check vacuous.
2. **Do not build the four 110M arms a second time.** Reuse the models the uniform-loss test
   already builds: either inside that test, or a module-scoped fixture both tests share. The
   suite's runtime should not grow by another ~7 s.
3. **Rewrite the loss check's comment** (test_model.py:49-52) to say what it does detect (the
   logit scale through the final norm, a stream swamped by something other than the embedding,
   non-finite values) and drop the claims it cannot back (a gate that starts closed — the
   mixer-level gate test pins that; a residual branch that starts too loud — the new std check
   pins that).
4. **Mutation-check it:** pass `STD` instead of `output_std(...)` for one of the projections in
   `deluge/model/model.py` (or in `make_mixer`), confirm the new assertion fails, restore
   (byte-identical), and show it in the fix report.
5. **Scope:** only `tests/test_model.py` changes. Do not touch `deluge/`. Do not fix the
   review's Minor findings; they are logged for the final review.

---

# Fix round 2 (after the scoped re-review of 0d5d814..0a05fd7)

The re-review found the std pin, the count, the mutation check and the scope met, and one
clause still open. It also showed that two parts of the round-1 ruling were the controller's
own errors; the ruling is corrected below.

## Open finding (verbatim from the re-review)

- **1b. The comment claims detections the loss check does not make** — NOT ADDRESSED.
  - `tests/test_model.py:58-59` says the check "detects stream scale through the final norm, streams swamped by something other than the embedding". The measurements say otherwise. A0 in memory, with every residual output projection scaled by s: s=0 15.347 FAIL; s=0.02 14.108 FAIL; s=0.05 11.111 FAIL; s=0.1 10.441 pass; s=0.3 10.425 pass; s=1 10.430 pass; s=3 10.433 pass; s=10 10.434 pass; s=100 10.434 pass; final norm removed 10.361 pass; embedding std x2 10.789 (+0.262) pass.
  - The check sees only a stream dominated by the input embedding (branches below about 5% of design), a gross logit-scale error, and non-finite values. A stream swamped by branch output passes up to x100, so :58-59 is the reverse of the truth.
  - :58-59 also contradicts :60-61. A too-loud branch is a stream swamped by something other than the embedding, and :60-61 correctly says the check does not see it.
  - Suggested replacement for :58-61:
    ```
    # It sees only a stream dominated by the input embedding (output projections
    # near zero: 15.3 nats), a logit scale off by more than ~2x, and non-finite
    # values. The final norm hides the residual stream's scale, so it does not see
    # a gate that starts closed (the mixer-level gate test pins that) or a residual
    # branch that starts too loud (the depth-std check below pins that).
    ```

## Corrected ruling (binding for round 2)

The round-1 ruling's item 3 put words in the comment ("a stream swamped by something other
than the embedding") that the review's own table contradicts, and its item 2 offered "a
module-scoped fixture both tests share" although the parameter-count test builds on the meta
device and can share nothing. Round 2 fixes both, and closes a hole the re-review found in
the target:

1. **The comment.** Replace the four lines at `tests/test_model.py:56-59` ("This detects ...
   pins that).") with the re-review's suggested replacement, verbatim.
2. **Drop the `arm_models` fixture.** It has one consumer, so it shares nothing. It holds all
   four ~110M models at once (2.0 GB against 0.76 GB) and builds all four when one case is
   selected, and it moved arms 2-4 off the seed they were built from. Restore the per-case
   build exactly as the plan wrote it (`cfg = arm(name)`, `torch.manual_seed(0)`,
   `model = build(cfg)`), and keep the new std and count assertions in the same test.
3. **The target comes from the spec, not from the code under test.** Write the target as spec
   §4.4's formula, `STD / math.sqrt(2 * cfg.n_blocks)`, rather than calling `output_std`, so a
   wrong formula in `init.py` cannot move the model and the target together. Drop the
   `output_std` import if nothing else uses it.
4. **Say which projection failed.** The std assertion's message names the block index and
   whether it is the mixer's projection or the FFN's `W_down`.
5. **Mutation-check** items 3 and 4: temporarily drop the `2` from `output_std`'s formula in
   `deluge/model/init.py`, confirm the test fails and the message names a block, then restore
   byte-identical (show a hash or an empty `git diff`).
6. **Scope:** only `tests/test_model.py` changes. Everything else in the round-1 ruling stands.
