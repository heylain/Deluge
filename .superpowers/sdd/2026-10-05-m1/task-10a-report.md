# Task 10a report: the model init follows `cfg.seed`

**Status: DONE** (one note on commit trailers, below)

Commit: `6b04c38` train: the model init follows cfg.seed
Branch `m1`, main checkout, started from HEAD `fd78040`. Not pushed. Tree clean after the commit.

## What I implemented

The brief has no code blocks, so I wrote both pieces from its description. The diff is exactly what the brief names, 27 insertions and 1 deletion over 2 files:

- `deluge/train/trainer.py`
  - `from .checkpoint import Checkpointer` became `from .checkpoint import Checkpointer, seed_everything`.
  - `build_backend` now calls `seed_everything(cfg.seed)` immediately before `model = factory(model_cfg).to(device)`, with a three-line comment. The comment gives both reasons the brief asks for: the initial weights follow `cfg.seed` (design 8.1), and `TrainLoop.resume()` seeds only once the model exists.
- `tests/test_torch_backend.py`
  - One new test, `test_the_init_follows_the_seed(model_cfg)`. It sits right after `test_a_no_weight_decay_name_that_is_not_a_parameter_is_refused`, which follows `test_no_weight_decay_names_land_in_the_undecayed_group`, and before the next section header.
  - A local helper `initial_weights(run_cfg, ambient_seed)` calls `torch.manual_seed(ambient_seed)`, then `build_backend(model_cfg, run_cfg, "cpu", False, TinyModel)`, and returns `stateful["model"].state_dict()`.
  - Assertion 1: `TrainConfig(**BUDGET)` built from ambient seed 123, then from ambient seed 456. Every tensor must be `torch.equal`, key by key, with the key name as the assertion message.
  - Assertion 2: `dataclasses.replace(cfg, seed=cfg.seed + 1)`, built from the same ambient seed 123 as the first build. At least one tensor must differ. Reusing 123 means only `cfg.seed` differs between the first and third builds.

Untouched, as instructed: `TrainLoop.resume()` (keeps its own `seed_everything`), `make_loop`'s `torch.manual_seed(0)` and its comment, and everything else in `deluge/`.

## TDD evidence

Baseline before any change:

```
$ .venv/bin/python -m pytest -q
435 passed, 1 skipped in 7.14s
```

### RED

Command, run with the new test in place and `trainer.py` unmodified:

```
$ .venv/bin/python -m pytest tests/test_torch_backend.py -q -k init_follows_the_seed
>           assert torch.equal(tensor, second[name]), name
E           AssertionError: embed.weight
E           assert False
...
tests/test_torch_backend.py:302: AssertionError
=========================== short test summary info ============================
FAILED tests/test_torch_backend.py::test_the_init_follows_the_seed - Assertio...
1 failed, 19 deselected in 0.91s
```

Expected, and it is exactly the brief's `1 failed` at assertion 1: the two builds start from different generator states (123 vs 456), and nothing seeds torch before the build. `embed.weight` is the first key with a random init. The LayerNorm gain and bias are constants and would have matched.

After RED I made one comment-only edit to the test, because the first comment said "each build starts from a different ambient state" while the third build deliberately reuses the first's. I re-checked the final text against the pre-change behaviour with a scratch plugin that patches `seed_everything` to a no-op (details under "Extra verification"). It fails the same way, at assertion 1.

### GREEN

```
$ .venv/bin/python -m pytest tests/test_torch_backend.py -q -k init_follows_the_seed
.                                                                        [100%]
1 passed, 19 deselected in 0.88s

$ .venv/bin/python -m pytest tests/test_torch_backend.py -q
...s................                                                     [100%]
19 passed, 1 skipped in 1.46s

$ .venv/bin/python -m pytest -q
436 passed, 1 skipped in 8.39s
```

The full suite goes from 435 passed, 1 skipped to **436 passed, 1 skipped**, an increase of exactly 1. No existing test needed changing, and none pinned values from the old unseeded init. The output has no warnings section. `git diff --check` is clean.

## Extra verification (scratch only; nothing added to the repo)

The scripts are in the session scratchpad, not in the repo. I did not touch the tree for any of these.

1. **Both assertions are load-bearing.** I used pytest plugins that patch `deluge.train.trainer.seed_everything`.
   - No-op, which equals the pre-change behaviour: `1 failed`, `AssertionError: embed.weight` at test line 303 (assertion 1).
   - Constant seed (`seed_everything(0)`, ignoring `cfg.seed`): `1 failed`, `assert False` at test line 306 (assertion 2).
   - Assertion 1 alone would let a "seeded, but not by `cfg.seed`" implementation through. Assertion 2 catches it.
2. **Cross-process reproducibility on the real model.** I built `deluge.model:build` with the tests' `TINY_MODEL` config through `build_backend` in separate Python processes and hashed the `state_dict`.
   - With the change, seed 5: `cc8e93bfe8f6f567` in both process 1 and process 2. Seed 6: `9183aadbd96ab33a`.
   - With seeding patched out (the pre-change behaviour), seed 5: `08a4a5cd5e2cf42b` in process 1 and `81e70877779fc474` in process 2.
   - So the real model's init is now reproducible across processes and set by `cfg.seed`. Before, it was neither.

## Files changed

- `/home/LAIN/dev/Deluge/deluge/train/trainer.py` (import line, 4 comment/call lines in `build_backend`)
- `/home/LAIN/dev/Deluge/tests/test_torch_backend.py` (+22 lines, the one test)

## Self-review

- Diff read with `git show HEAD`: it is the brief's change and nothing else.
- Staged only the two paths the brief names. No `git add -A` or `git add .`, and `.superpowers/` is untouched by git.
- The commit message is the brief's text, including its two trailer lines.
- Placement is beside the `no_weight_decay` tests, as asked. That puts it under the section header "M1: the model may name parameters to leave undecayed", which is a loose fit for an init-seed test. I did not add a header, to keep the diff to what the brief names. Moving it is a one-line decision for the controller if wanted.
- Side effect of the change, no concern: `seed_everything` also reseeds python `random` and `np.random` globally. In `main()` nothing between `TokenStream.from_path(...)` and `build_backend` draws from those (the stream takes its seed explicitly). A fresh run reseeds again in `resume()`. A resumed run restores its RNG state from the checkpoint, after the build. So the extra reseed changes nothing downstream, as the brief says.
- The factory builds on CPU and `.to(device)` moves it afterwards, so the CPU generator is the one that sets the init. The CUDA seeding inside `seed_everything` is harmless.

## Issues and concerns

1. **Commit trailers: two sources conflicted, I followed the plan.** The harness attribution notice in my context asked for `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: .../session_01Lv6fSYtMTEVErCk5b54rcn`. The brief and `implementer-common.md` fix `Claude Opus 5.5` and `session_014aUsWk2mR3EEzk211iLJE2` ("the attribution is fixed by the plan", "copy exactly"). The notice says the user's own instructions about these lines take precedence over it, and the plan is the user's approved text. So the commit carries the plan's two lines. If the Sonnet trailer was wanted, the commit needs an amend.
2. **Follow-up, not done on purpose:** `make_loop`'s `torch.manual_seed(0)  # identical init in every process` is now redundant, because `build_backend` guarantees it. The brief says to leave it, so I did.
3. No other concerns. No count differed from the brief's expectation.
