### Task 9: The verdict's early-read baseline and the M1 amendment

**Files:**
- Modify: `scripts/m1_verdict.py`
- Modify: `docs/superpowers/specs/2026-10-01-m1-design.md` (§8.3, a dated
  amendment)
- Modify: `docs/superpowers/plans/2026-10-05-m1.md` ("After the plan", step
  5)
- Test: `tests/test_m1_verdict.py`

**Interfaces:**
- Produces: `m1_verdict.py a1 --early-baseline RUN`. The early-read table and
  the "conv's worth" line use RUN as the CfC baseline. noise₀ is still
  computed from the A0 roles (`--run` substitutions included). RUN must be an
  `m1-*` run, must pass `role_problems` as role `m1-a0-cfc-s1` (mixer, budget
  and seed), and is named in the table. It is valid only with `a1`.

- [ ] **Step 1: Failing tests.**
  - `test_early_baseline_replaces_cfc_in_early_read_only`: with fixtures
    where cfc-s1 = 6.50, cfc-s2 = 6.52 (noise₀ 0.02), the baseline 6.40 and
    conv 6.44:
    - the early line reads `+2.00 noise0`;
    - the A0 noise₀ stays 0.02, not |6.40 − 6.52|.
  - `test_early_baseline_must_match_cfc_s1_role`
  - `test_early_baseline_must_be_m1_run`
  - `test_early_baseline_only_with_a1`
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: The M1 amendment.** Add a paragraph to M1 spec §8.3 under
  "Early A1 read", headed `Amendment 2026-11-07 (before any batch-1
  result)`. It states the hardware rule from this plan's Global Constraints
  word for word, and points to the Vast design. Plan step 5 gets one line
  saying the same, plus the `--early-baseline` usage.
- [ ] **Step 6: Commit.** `verdict: --early-baseline for a cross-hardware rerun; M1 amendment (hardware rule)`

---

