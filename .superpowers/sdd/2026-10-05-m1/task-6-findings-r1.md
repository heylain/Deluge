# Task 6 — fix round 1: the open finding and the controller's ruling

## The finding (verbatim from the task review of 68c6b91..ee6e2b9)

- **Plan-mandated: the CfC and the LRU duplicate their shared init and `decay` verbatim.**
  - **Where:**
    - cfc.py:61-62, 65-70 ≡ lru.py:36-37, 39-44: W_v / W_out normal, W_f = 0, b_f = `decay_bias`, W_g = 0, b_g = `GATE_BIAS`, h0 = 0.
    - cfc.py:73-75 ≡ lru.py:46-47: `decay`.
    - cfc.py:50, 52-55, 57 ≡ lru.py:27-32: the six shared parameters.
  - **Why it matters:** A1 reads CfC − LRU as "what the conv is worth" (lru.py:5-6), which assumes both arms start from the same decay and gate init. The brief shared the forward half (`gated_scan_readout`, cfc.py:32-41) for exactly that reason, but not this half.
  - **Test gap:** tests pin b_f (test_mixers.py:146-148) and b_g (:151-156) for both arms. W_f = 0 is pinned only for the CfC (:143), and h0 = 0 for neither. The two copies can drift with no failing test.
  - **Fix:** one definition both arms use. Either a base class that holds those six parameters, their init and `decay`, which the CfC extends with the conv; or at least an init.py helper for the W_f / W_g / h0 block plus a shared `decay`.

## The controller's ruling (binding for this fix)

Accepted. Spec §4.2 defines the LRU as "CfC without the conv and without Δ", and A1 reads
CfC − LRU as the conv's worth, so the two arms must share their decay, gate and readout by
construction, not by two copies kept in step by hand.

What the fix must do:

1. **One definition.** A shared base class in `deluge/model/mixers/cfc.py`, beside
   `gated_scan_readout` ("the part CfC and the LRU share"). It owns `W_v`, `W_f` (bias is b_f),
   `W_g` (bias is b_g), `W_out`, `h0` and `norm_h`, their init, `decay`, `n_decay_heads`, `cfg`
   and `out_std`. `CfC` extends it with `conv` and `conv_buf0` and their init; `LRU` adds only
   its forward. Neither `CfC` nor `LRU` subclasses the other (`isinstance(cfc, LRU)` stays
   False). The base class's name, and whether `gated_scan_readout` becomes one of its methods,
   are your call; its docstring says why it exists (the A1 contrast).
2. **Interfaces unchanged** (later tasks 7, 8 and 10 build on them, and their plan diffs were
   written against these names): `CfC(d_model, cfg: CfCMixer, out_std=STD)`,
   `LRU(d_model, cfg: LRUMixer, out_std=STD)`; every parameter name, so every state_dict key
   (Task 8's `no_weight_decay()` matches the suffix `conv_buf0`; checkpoints load by key);
   `.n_decay_heads`, `.decay(x)`, `.cfg`, `.out_std`; `forward(x, state=None, delta=None)` and
   what it returns; the LRU's `ValueError` on a delta. Do not touch
   `deluge/model/mixers/__init__.py`, `base.py`, `gated_conv.py` or `init.py`: Task 7's plan
   diff patches `mixers/__init__.py` and must still apply.
3. **Behaviour unchanged, shown.** Before editing, run a scratch script that builds a CfC and
   an LRU under a fixed `torch.manual_seed` (the configs tests/test_mixers.py uses are fine),
   runs a forward on a fixed input (a length that crosses the 64-token scan chunk), and saves
   the state_dicts and outputs. After the change, run it again and compare: every state_dict
   key `torch.equal`, outputs and states `torch.equal`. Keep the shared `nn.Linear`s
   constructed in today's order (W_v, W_f, W_g, W_out) so the seeded draws match. Scratch
   files go in `/tmp/claude-1000/-home-LAIN-dev-Deluge/04d24ee4-d7cc-4c33-bfa9-24b712e42790/scratchpad/`,
   never in the repo.
4. **Close the test gap.** Add a test to `tests/test_mixers.py` that pins the shared init on
   both arms: `W_f.weight == 0`, `W_g.weight == 0` and `h0 == 0` for the CfC and the LRU
   (b_f and b_g are already pinned for both). Mutation-check it: make one arm's copy drift
   (e.g. a nonzero `h0` init for one arm only, which the shared definition now makes awkward —
   then patch the built module instead) and confirm the test fails, then restore.
5. **Scope.** Do not fix the review's Minor findings; they are logged for the final review.
