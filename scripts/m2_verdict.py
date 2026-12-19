#!/usr/bin/env python
"""Write the A2 verdict table into docs/results/m2.md (M2 stage 1 design 7, 9).

    python scripts/m2_verdict.py a2                   # after the batch
    python scripts/m2_verdict.py --dry-run rehearse-m2-sum
    python scripts/m2_verdict.py a2 --run m2-a2-sum-s1=m2-a2-sum-s1-b

The rule (deluge/eval/m2.py) was pre-registered on 2026-12-17, before any
stage 1 result existed. Reads only docs/results/runs/<name>/, which the export
workflow commits -- never Kaggle. A0 is M1's m1-a1d-cfc-s1..3, reused; the
arms are m2-a2-sum-s1..3 and m2-a2-glob-s1..3. Writes only between the marker
comments in m2.md; the prose around them is written by hand. --dry-run parses
one run, under any name, and prints what it read without judging or writing.

--run ROLE=RUN reads a rerun in place of the run a role names, under a new
name; the table names every run it read, so a substitution is on the record.
The rerun must be an m2-* run, and no run stands in for two roles.

Before judging, every run read must be what its role was pre-registered as
(deluge/eval/m2.py ROLES: mixer, budget, seed, summary sources, global layers,
from its final_eval.json), and the nine must share one dataset. Otherwise
nothing is judged and nothing written, and each problem is named.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deluge.eval.m1 import (data_problems, repeated_runs, replace_block,  # noqa: E402
                            role_problems)
from deluge.eval.m2 import (A2_A0, A2_GLOB, A2_SUM, ROLE_FIELDS, ROLES,  # noqa: E402
                            SEED_ROLES, a2_verdict, render_a2)
from m1_verdict import load, refuse  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "docs/results/runs"
PAGE = REPO / "docs/results/m2.md"
# Where the roles' configs are, for refuse(): the M2 stage 1 design's batch
# table, and its A0 fallback (docs/superpowers/specs/2026-12-17-m2-stage1-design.md).
DESIGN = "M2 stage 1 design 6.2, and 5.4 for A0"


def main(argv=None, root: Path = RUNS, page: Path = PAGE) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("verdict", nargs="?", choices=("a2",))
    parser.add_argument("--dry-run", metavar="RUN")
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN",
                        help="read RUN in place of ROLE's run, e.g. "
                             "m2-a2-sum-s1=m2-a2-sum-s1-b; repeatable")
    args = parser.parse_args(argv)
    if args.dry_run:
        [run] = load(root, [args.dry_run])
        print(run)
        return 0
    if args.verdict is None:
        parser.error("name a verdict (a2) or pass --dry-run RUN")

    roles = (*A2_A0, *A2_SUM, *A2_GLOB)
    reruns = dict(item.partition("=")[::2] for item in args.run)
    for role, name in reruns.items():
        if role not in roles:
            parser.error(f"--run {role}={name}: {role} is not one of {', '.join(roles)}")
        if not name.startswith("m2-"):
            parser.error(f"--run {role}={name}: a rerun must be an m2-* run")
    resolved = {role: reruns.get(role, role) for role in roles}
    repeated = repeated_runs(resolved)
    if repeated:
        parser.error("; ".join(repeated))

    judged = dict(zip(roles, load(root, [resolved[role] for role in roles])))
    refuse(role_problems(judged, ROLES, ROLE_FIELDS, SEED_ROLES)
           + data_problems(list(judged.values())), DESIGN)
    a0, summaries, glob = ([judged[role] for role in group]
                           for group in (A2_A0, A2_SUM, A2_GLOB))
    verdict = a2_verdict(a0, summaries, glob)
    body = render_a2([*a0, *summaries, *glob], verdict)
    print(f"A2: {verdict.outcome}")
    page.write_text(replace_block(page.read_text(), "a2", body, prefix="m2_verdict"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
