### Task 2: The head-batched scan

The training scan (design §5). λ is per head, so within a chunk one [C, C] decay matrix serves all of a head's channels. The intra-chunk work is one batched matmul, a 64-step loop carries state between chunks, and everything runs in fp32 with autocast off.

**Files:**
- Create: `deluge/kernels/head_scan.py`
- Test: `tests/test_head_scan.py`

**Interfaces:**
- Consumes: `sequential_scan` (the reference, in tests only).
- Produces: `head_chunked_scan(log_a: [B, T, H], bv: [B, T, H*P], h0: [B, H*P], chunk: int) -> (states: [B, T, H*P] fp32, h_last: [B, H*P] fp32)`. Channels are head-major: head j owns channels j·P … (j+1)·P − 1. log a ≤ 0 is the caller's invariant, and the function does not check it.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_head_scan.py`:**

```python
"""The head-batched scan must equal the sequential reference, forwards and backwards.

head_chunked_scan is the scan every CfC and LRU layer trains on in M1, so this
file is to it what test_scan_parity.py is to the reference chunked scan. The
reference takes log a per channel; per-head log a is expanded to it with
repeat_interleave, which is exactly the broadcast spec 3 describes.
"""

import pytest
import torch

from deluge.kernels.head_scan import head_chunked_scan
from deluge.kernels.reference.scan import sequential_scan

# Spec 3's init range: a in [0.9, 0.999] at Delta=1.
LOG_A_MIN, LOG_A_MAX = -0.10536, -0.001
HEADS, PER_HEAD = 3, 4


def make(batch=2, time=100, seed=0, log_a_min=LOG_A_MIN, log_a_max=LOG_A_MAX,
         requires_grad=False):
    generator = torch.Generator().manual_seed(seed)
    span = log_a_max - log_a_min
    log_a = log_a_min + span * torch.rand(batch, time, HEADS, generator=generator)
    bv = torch.randn(batch, time, HEADS * PER_HEAD, generator=generator)
    h0 = torch.randn(batch, HEADS * PER_HEAD, generator=generator)
    if requires_grad:
        for tensor in (log_a, bv, h0):
            tensor.requires_grad_(True)
    return log_a, bv, h0


def reference(log_a, bv, h0):
    return sequential_scan(log_a.repeat_interleave(PER_HEAD, dim=-1), bv, h0)


@pytest.mark.parametrize("chunk", [1, 16, 64])
@pytest.mark.parametrize("time", [1, 63, 64, 100, 128])
def test_matches_the_sequential_scan(chunk, time):
    # time 63, 100: a ragged final chunk, padded with log a = 0 and bv = 0.
    log_a, bv, h0 = make(time=time)
    expected, expected_last = reference(log_a, bv, h0)
    got, got_last = head_chunked_scan(log_a, bv, h0, chunk)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_last, expected_last, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk", [16, 64])
def test_gradients_match_the_sequential_scan(chunk):
    def grads(scan, **kwargs):
        log_a, bv, h0 = make(requires_grad=True)
        states, last = scan(log_a, bv, h0, **kwargs)
        weights = torch.arange(1, states.shape[1] + 1)[None, :, None]
        ((states * weights).sum() + last.sum()).backward()
        return log_a.grad, bv.grad, h0.grad

    for expected, got in zip(grads(reference), grads(head_chunked_scan, chunk=chunk)):
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_long_chunks_do_not_underflow():
    # exp(L_s) is below float32's smallest normal a few hundred tokens into a
    # chunk at a = 0.9; the difference-of-logs form never forms it.
    log_a, bv, h0 = make(time=512, log_a_min=-0.105, log_a_max=-0.105)
    states, last = head_chunked_scan(log_a, bv, h0, 512)
    assert torch.isfinite(states).all() and torch.isfinite(last).all()
    torch.testing.assert_close(states, reference(log_a, bv, h0)[0], rtol=1e-4, atol=1e-5)


def test_fast_decay_stays_finite_forwards_and_backwards():
    # lambda = 5 across a 64-token chunk: the above-diagonal exponent reaches
    # 5 * 63 = 315, far past exp's float32 overflow at ~88.7.
    def run(scan, **kwargs):
        log_a, bv, h0 = make(time=128, log_a_min=-5.0, log_a_max=-5.0, requires_grad=True)
        states, last = scan(log_a, bv, h0, **kwargs)
        (states.sum() + last.sum()).backward()
        return states.detach(), log_a.grad, bv.grad, h0.grad

    for expected, got in zip(run(reference), run(head_chunked_scan, chunk=64)):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_the_last_state_is_the_last_row():
    log_a, bv, h0 = make(time=100)
    states, last = head_chunked_scan(log_a, bv, h0, 64)
    assert torch.equal(states[:, -1], last)


def test_runs_in_fp32_under_autocast():
    # Spec 3: a is materialised in fp32. A bf16 cumulative sum near a = 1
    # would lose the time constant the model is learning.
    log_a, bv, h0 = make()
    expected, _ = head_chunked_scan(log_a, bv, h0, 16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, _ = head_chunked_scan(log_a, bv, h0, 16)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, expected)


def test_rejects_a_width_that_does_not_split_into_heads():
    log_a, bv, h0 = make()
    with pytest.raises(ValueError, match="channels per head"):
        head_chunked_scan(log_a, bv[..., :-1], h0[..., :-1], 16)


def test_rejects_a_non_positive_chunk():
    log_a, bv, h0 = make()
    with pytest.raises(ValueError, match="chunk"):
        head_chunked_scan(log_a, bv, h0, 0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_head_scan.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'deluge.kernels.head_scan'`.

- [ ] **Step 3: Write the scan**

**Create `deluge/kernels/head_scan.py`:**

```python
"""Head-batched chunked scan: the training scan of M1, in plain PyTorch.

    h_t = a_t * h_{t-1} + bv_t,   a_t = exp(log_a_t), one log_a per decay head

kernels/reference/scan.py takes log a per channel and materialises a
[B, C, C, D] decay tensor per chunk. That is right for a reference and unfit
for training at 4096 tokens. Spec 3 makes lambda per head, so within a chunk
one [C, C] decay matrix serves all P channels of a head, and the intra-chunk
work for the whole sequence is one batched matmul (SSD-style):

  1. intra-chunk, every chunk at once: decay[b, h, n, t, s] = exp(L_t - L_s)
     for s <= t, with L the within-chunk cumulative sum of log a, and
     within = decay @ bv
  2. inter-chunk: a loop over the N chunks carries the chunk-end state forward
  3. combine: states = within + exp(L_t) * h_chunk_start

Same numerics as the reference: fp32 with autocast off, and decay formed as a
difference of logs, never a ratio. tests/test_head_scan.py holds it to
sequential_scan forwards and backwards. A Triton kernel replaces it at M3
(M1 design D2); until then it is the only training scan, and the mixers import
it directly -- the kernel registry arrives with a second implementation.
"""

import torch
import torch.nn.functional as F

__all__ = ["head_chunked_scan"]


def head_chunked_scan(log_a: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor,
                      chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The recurrence with per-head decay, parallel within chunks.

    log_a: [batch, time, heads], <= 0. bv: [batch, time, width] with width a
    whole number of channels per head, laid out head-major (head j owns
    channels j*P .. (j+1)*P - 1). h0: [batch, width].
    Returns (states [batch, time, width], h after the last t [batch, width]),
    both fp32.

    log_a <= 0 is the caller's invariant (log_a = -Delta * softplus(...)) and
    is not checked here: the check is a GPU sync per layer per step.
    """
    _check(log_a, bv, h0, chunk)
    batch, time, heads = log_a.shape
    width = bv.shape[-1]
    per_head = width // heads

    with torch.autocast(device_type=log_a.device.type, enabled=False):
        log_a, bv, h = log_a.float(), bv.float(), h0.float()
        pad = (-time) % chunk
        if pad:
            # log a = 0 and bv = 0 leave the state where it is, so padding the
            # ragged final chunk cannot move any real position.
            log_a = F.pad(log_a, (0, 0, 0, pad))
            bv = F.pad(bv, (0, 0, 0, pad))
        n = (time + pad) // chunk

        la = log_a.reshape(batch, n, chunk, heads).permute(0, 3, 1, 2)            # [B,H,N,C]
        x = bv.reshape(batch, n, chunk, heads, per_head).permute(0, 3, 1, 2, 4)   # [B,H,N,C,P]
        cumulative = torch.cumsum(la, dim=-1)                                     # L_t
        exponent = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)           # [B,H,N,C,C]
        causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=la.device))
        # -inf before the exp, never a mask after it: above the diagonal the
        # exponent is positive and overflows (the reference scan's old NaN).
        decay = torch.exp(exponent.masked_fill(~causal, float("-inf")))
        within = decay @ x                                                        # [B,H,N,C,P]

        carry = torch.exp(cumulative[..., -1])                                    # [B,H,N]
        state = h.reshape(batch, heads, per_head)
        starts = []
        for j in range(n):
            starts.append(state)
            state = carry[:, :, j, None] * state + within[:, :, j, -1]
        start = torch.stack(starts, dim=2)                                        # [B,H,N,P]

        states = within + torch.exp(cumulative).unsqueeze(-1) * start.unsqueeze(3)
        states = states.permute(0, 2, 3, 1, 4).reshape(batch, n * chunk, width)[:, :time]
    return states, states[:, -1]


def _check(log_a: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor, chunk: int) -> None:
    if log_a.ndim != 3 or bv.ndim != 3:
        raise ValueError(f"expected log_a [batch, time, heads] and bv [batch, time, "
                         f"width], got {tuple(log_a.shape)} and {tuple(bv.shape)}")
    if log_a.shape[:2] != bv.shape[:2]:
        raise ValueError(f"log_a {tuple(log_a.shape)} and bv {tuple(bv.shape)} must "
                         f"agree on batch and time")
    heads, width = log_a.shape[2], bv.shape[2]
    if width % heads:
        raise ValueError(f"bv width ({width}) must be a whole number of channels per "
                         f"head ({heads} heads)")
    if h0.shape != (bv.shape[0], width):
        raise ValueError(f"h0 {tuple(h0.shape)} must be [batch, width] = "
                         f"{(bv.shape[0], width)}")
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_head_scan.py -q`
Expected: `23 passed`. Then `$PY -m pytest -q`: `323 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/kernels/head_scan.py tests/test_head_scan.py
git commit -F - <<'EOF'
kernels: head-batched chunked scan, the M1 training scan

Per-head decay shares one [C, C] matrix across a head's channels, so the
intra-chunk work is one batched matmul. fp32 with autocast off, decay as
a difference of logs masked before the exp; held to sequential_scan
forwards and backwards.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

