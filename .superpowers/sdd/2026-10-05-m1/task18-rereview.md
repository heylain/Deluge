# Task 18 re-review: fc423ce..8399476 (2026-11-05)

Verdict: ready to merge, Yes.
- Every finding (M1-M6, Rec 1-3) is ADDRESSED.
- The rulings are sound:
  - the dirty-tree decline holds on YAGNI;
  - the M6 partial pushback holds;
  - moving the unlink keeps R2's guarantee at every kill point and fixes M3 at
    its cause.
- Every code commit is green on its own.
- Suites reproduced: .venv 575 passed, 1 skipped; .venv-cuda 568 passed, 8
  skipped.

New issues: Minor 1-2, nits 3-6.

1. tests/test_prep.py:206-231: the kill-point test kills only at os.replace,
   so the unlink is never a kill point. A mutant that moves the unlink to
   between the heldout and train renames passes all of test_prep.py, and a real
   kill in that window is R2's hazard.
   - Fix: patch prep.Path.unlink so that it also appends to calls, and use
     kill_at 1-4. Tried in an export: it catches the mutant at [2-used] and
     keeps the other catches.
   - Alternative: record the unlink in the order test.
2. Plan Execution notes (2026-10-05-m1.md:7223-7229) attribute dbe8a3e and
   96d12a6 to "before the push". The push was origin/m1 = a82614e, and
   deluge-long4k was built with the unlink at the start. "A rebuild into a used
   directory never looks complete" overstates: it should say "a rebuild killed
   between its renames".
3. Nit: prep.py:113-114, "stops before its renames, for whatever reason",
   overclaims for the one-syscall window. Use "stops before it removes the
   earlier provenance.json".
4. Nit: the kill test assumes the two fixture builds differ in every file;
   add a precondition assert. builds[0] is unreachable at kill_at <= 3
   (documentation only).
5. Nit: render() still accepts `--builder-commit=abc` (kaggle_prep.py:58).
   Since 96d12a6 the kernel then exits 2 after its clone and pip install,
   where before the kernel's own flag won. This is loud but costs a kernel
   start. Optional: refuse the `--builder-commit=` and `--out=` forms in
   render().
6. Nit: e0908fe's subject is narrow, but its body covers everything (acceptable).

Optional, under M2: --builder-commit's help could say that uncommitted
changes are not recorded.

Declined to judge:
- durability of the unlink before the renames on power loss;
- the uv install's index URL;
- the 2.356B figure for 10BT, which is recorded only in auto-memory.
