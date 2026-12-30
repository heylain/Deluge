### Task 1: Mask the reference scan before the exp

The reference `chunked_scan` returns NaN at λ = 1.5 with chunk 64 (design §5): above the diagonal `exp(L_t − L_s)` overflows, and inf × 0 is NaN. Task 2's scan is held to this reference, so the reference is fixed first.

**Files:**
- Modify: `deluge/kernels/reference/scan.py` (`chunked_scan` and its docstring)
- Test: `tests/test_scan_parity.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `chunked_scan(log_a, bv, h0, chunk)`, with its signature unchanged; now finite for any log a ≤ 0.

- [ ] **Step 1: Write the failing test**

**Modify `tests/test_scan_parity.py`:**

```diff
--- a/tests/test_scan_parity.py
+++ b/tests/test_scan_parity.py
@@ -167,3 +167,21 @@ def test_rejects_a_non_positive_chunk():
     log_a, bv, h0 = make()
     with pytest.raises(ValueError, match="chunk"):
         chunked_scan(log_a, bv, h0, 0)
+
+
+@pytest.mark.parametrize("lam", [1.5, 5.0])
+def test_fast_decay_stays_finite_forwards_and_backwards(lam):
+    # M1 review finding 1: above the diagonal exp(L_t - L_s) is positive.
+    # Masking it after the exp let it overflow to inf once a channel decayed
+    # faster than a ~ 0.24 across a 64-token chunk, and inf * 0 is NaN in both
+    # passes -- one short-memory head would have read as "CfC is unstable".
+    def run(scan, **kwargs):
+        log_a, bv, h0 = make(time=128, log_a_min=-lam, log_a_max=-lam,
+                             requires_grad=True)
+        states, last = scan(log_a, bv, h0, **kwargs)
+        (states.sum() + last.sum()).backward()
+        return states.detach(), log_a.grad, bv.grad, h0.grad
+
+    for reference, candidate in zip(run(sequential_scan), run(chunked_scan, chunk=64)):
+        assert torch.isfinite(candidate).all()
+        torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-5)
```

- [ ] **Step 2: Run it to see it fail**

Run: `$PY -m pytest tests/test_scan_parity.py -q`
Expected: `2 failed, 26 passed`, namely `test_fast_decay_stays_finite_forwards_and_backwards[1.5]` and `[5.0]` (NaN in the chunked scan).

- [ ] **Step 3: Fix the scan**

**Modify `deluge/kernels/reference/scan.py`:**

```diff
--- a/deluge/kernels/reference/scan.py
+++ b/deluge/kernels/reference/scan.py
@@ -69,7 +69,8 @@ def chunked_scan(log_a: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor,
     as a ratio exp(L_t) / exp(L_s). They are algebraically identical; the ratio
     is not usable, because exp(L_s) underflows to zero a few hundred tokens into
     a chunk at a = 0.9 and the division then produces infinities. Since
-    log a <= 0, every exp(L_t - L_s) here is in (0, 1].
+    log a <= 0, every exp(L_t - L_s) with s <= t is in (0, 1]. The s > t
+    exponents are positive, and are masked to -inf before the exp (below).
 
     This materialises the chunk x chunk decay matrix, which the Triton kernel
     will hold in registers one tile at a time. Memory is O(batch * chunk^2 *
@@ -90,11 +91,16 @@ def chunked_scan(log_a: torch.Tensor, bv: torch.Tensor, h0: torch.Tensor,
         width = stop - start
 
         cumulative = torch.cumsum(log_a_c, dim=1)                  # [B, C, D]
-        # decay[b, t, s, d] = exp(L_t - L_s), the decay applied to bv_s by time t
-        decay = torch.exp(cumulative.unsqueeze(2) - cumulative.unsqueeze(1))
+        # decay[b, t, s, d] = exp(L_t - L_s), the decay applied to bv_s by time t.
+        # Above the diagonal (s > t) the exponent is positive, so it is set to
+        # -inf *before* the exp. Masking after it lets the exp overflow once a
+        # channel decays fast (a below ~0.24 across a 64-token chunk), and
+        # inf * 0 is NaN forwards and backwards.
+        exponent = cumulative.unsqueeze(2) - cumulative.unsqueeze(1)
         causal = torch.tril(torch.ones(width, width, dtype=torch.bool,
                                        device=log_a.device))
-        decay = decay * causal[None, :, :, None]
+        decay = torch.exp(exponent.masked_fill(~causal[None, :, :, None],
+                                               float("-inf")))
 
         carried = torch.exp(cumulative) * h_prev.unsqueeze(1)
         within = (decay * bv_c.unsqueeze(1)).sum(dim=2)
```

- [ ] **Step 4: Run it to see it pass**

Run: `$PY -m pytest tests/test_scan_parity.py -q`
Expected: `28 passed`. Then `$PY -m pytest -q`: `300 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/kernels/reference/scan.py tests/test_scan_parity.py
git commit -F - <<'EOF'
kernels: mask the reference chunked scan before the exp

Above the diagonal exp(L_t - L_s) is positive, and once a channel decays
faster than a ~ 0.24 across a 64-token chunk it overflows; inf * 0 was
NaN in both passes. The exponents are now -inf before the exp.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

