### Task 10a: The model init follows `cfg.seed`

A task the controller added (ledger: Task 4, the ruling on its Important 2). It is not in the plan file, and there is no code block to copy: you write the change from this description. The spec, `docs/superpowers/specs/2026-10-01-m1-design.md`, is the authority.

**Why.** `deluge/train/trainer.py`'s `build_backend` builds the model (`model = factory(model_cfg).to(device)`) before anything seeds torch. `TrainLoop.resume()` calls `seed_everything(cfg.seed)` only later, on a fresh start, after the model exists. torch seeds its default generator differently in every process, so today a run's initial weights cannot be reproduced and do not depend on `cfg.seed` at all. The spec says they do. Design §8.1 (spec lines 394-397): "Same seed means the same data order, so arms on the same seed are paired on data. (Init differs between architectures whatever the seed.) Another seed changes both data order and init, which slightly overstates the noise of a paired comparison: the A1 bar gets stricter, and A0's tolerance looser." `configs/train/screen_seed2.yaml:4` says the same: "The seed sets both the data order and the init." Both are false until the init is seeded. A1's three seeds per arm (design D4) are meant to sample init noise as well as data-order noise.

**Files:**
- Modify: `deluge/train/trainer.py` (`build_backend` only)
- Test: `tests/test_torch_backend.py`

**Interfaces:** none new. `build_backend(model_cfg, cfg, device, data_parallel, factory) -> (step_fn, stateful)` keeps its signature and return.

- [ ] **Step 1: Write the failing test**

Add one test to `tests/test_torch_backend.py`, beside the other tests that call `build_backend` directly (near `test_no_weight_decay_names_land_in_the_undecayed_group`). Call it `test_the_init_follows_the_seed`. It must show:

1. Two builds through `build_backend` with the same `TrainConfig(**BUDGET)` give identical initial weights, even when torch's global generator is in a different state before each build. Set `torch.manual_seed(123)` before the first build and `torch.manual_seed(456)` before the second, so the test cannot pass by accident of test order. Use a factory that builds a fresh module with random init. `TinyModel`, which the file already defines, is fine. Compare with `torch.equal`, key by key, over `stateful["model"].state_dict()`.
2. A build with another seed, `dataclasses.replace(cfg, seed=cfg.seed + 1)`, gives different initial weights: at least one tensor differs.

Run: `.venv/bin/python -m pytest tests/test_torch_backend.py -q -k init_follows_the_seed`
Expected: `1 failed`. Assertion 1 fails, because the two builds start from different generator states. Keep the failing output for your report.

- [ ] **Step 2: Seed before the build**

In `build_backend`, call `seed_everything(cfg.seed)` immediately before `model = factory(model_cfg).to(device)`. `seed_everything` is in `deluge/train/checkpoint.py`. Add it to the existing `from .checkpoint import Checkpointer` line at the top of `trainer.py`. `checkpoint.py` is safe to import without torch. Put a short comment on the call saying why: the initial weights must follow `cfg.seed` (design §8.1), and `TrainLoop.resume()` seeds only once the model exists.

Change nothing else in `deluge/`. `TrainLoop.resume()` keeps its own `seed_everything` call: it still resets the generators before the first step of a fresh run. A resumed run restores both its weights and its RNG state from the checkpoint, so seeding the init changes nothing there.

- [ ] **Step 3: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_torch_backend.py -q`. Expected: every test passes, including the new one. Then run `.venv/bin/python -m pytest -q`. The full suite's count goes up by exactly 1 from what it was before this task.

If an existing test fails because it pinned values made under the old, unseeded init, stop and report NEEDS_CONTEXT with the output. Do not edit it.

`make_loop`'s `torch.manual_seed(0)` (with the comment "identical init in every process") becomes redundant, because `build_backend` now guarantees it. Leave it as it is: this task's diff stays minimal.

- [ ] **Step 4: Commit**

```bash
git add deluge/train/trainer.py tests/test_torch_backend.py
git commit -F - <<'EOF'
train: the model init follows cfg.seed

build_backend built the model before anything seeded torch, and resume()
seeds only after that, so a run's initial weights were neither
reproducible nor set by its seed. Design 8.1 has another seed change
both the data order and the init; seed before the build.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```
