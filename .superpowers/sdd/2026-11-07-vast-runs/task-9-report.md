# Task 9 report
Implemented `m1_verdict.py a1 --early-baseline RUN` (m1-* only, a1 only, must pass role_problems as m1-a0-cfc-s1; used only in render_early; noise0 unchanged). Amendment added to M1 spec 8.3 (hardware rule verbatim from Global Constraints, pointer to Vast design) and plan step 5.
Tests: 4 new in tests/test_m1_verdict.py. RED: 2 failed with "unrecognized arguments: --early-baseline" (the other 2 passed only via argparse SystemExit, so I tightened them with capsys message asserts). GREEN: 48 passed in file; full suite 591 passed, 1 skipped.
Note: fixtures need in_run near the final loss (6.5 losses with default in_run 3.5 read as unstable and suppress the early block).
Files: scripts/m1_verdict.py, tests/test_m1_verdict.py, docs/superpowers/specs/2026-10-01-m1-design.md, docs/superpowers/plans/2026-10-05-m1.md.
Concerns: baseline is not checked for dataset equality with other runs (data_problems covers only binding runs, as before for early runs).
