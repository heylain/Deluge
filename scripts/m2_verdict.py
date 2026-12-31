#!/usr/bin/env python
"""Write an M2 verdict table into docs/results/m2.md (stage 1 design 7, 9; stage 2 design 7, 9).

    python scripts/m2_verdict.py a2                   # stage 1, after its batch
    python scripts/m2_verdict.py s2                   # stage 2, after its batch
    python scripts/m2_verdict.py --dry-run rehearse-m2-sum
    python scripts/m2_verdict.py a2 --run m2-a2-sum-s1=m2-a2-sum-s1-b
    python scripts/m2_verdict.py s2 --accept-platform driver=621.10

a2 is stage 1's rule (deluge/eval/m2.py, pre-registered on 2026-12-17): A0 is
M1's m1-a1d-cfc-s1..3, reused; the arms are m2-a2-sum-s1..3 and
m2-a2-glob-s1..3. s2 is stage 2's (deluge/eval/m2_s2.py, pre-registered on
2026-12-29): G is stage 1's m2-a2-glob-s1..3, reused, the baseline in A0's
place below; the arms are m2-s2-vec-s1..3 and m2-s2-mat-s1..3. Both read only
docs/results/runs/<name>/, which the export workflow commits -- never Kaggle --
and write only between their own marker comments in m2.md (m2_verdict:a2,
m2_verdict:s2); the prose around them is written by hand. --dry-run parses
one run, under any name, and prints what it read without judging or writing.

--run ROLE=RUN reads a rerun in place of the run a role names, under a new
name; the table names every run it read, so a substitution is on the record.
The rerun must be an m2-* run, and no run stands in for two roles.

Before judging, every run read must be what its role was pre-registered as
(the rule module's ROLES: mixer, budget, seed, summary sources, global layers,
from its final_eval.json), and the nine must share one dataset. Otherwise
nothing is judged and nothing written, and each problem is named.

The nine must also have run on the baseline's software and GPU (design 4,
anti-goals of both stages): every session's env in each run's platform.json
(torch, CUDA, cuDNN, driver, GPU names and count, micro_batch, data_parallel)
and the run's gpu must equal the baseline's, the first session of the run read
for m1-a1d-cfc-s1 (a2: A0) or m2-a2-glob-s1 (s2: G). A missing
platform.json, or any difference, is refused like a role problem, naming the
run, the session and the field -- before anything is judged, so the owner
decides on a mismatch before seeing an outcome. --accept-platform FIELD=VALUE
(repeatable) accepts sessions whose FIELD is VALUE, as the refusal shows it,
where the baseline's differs; the table states what was accepted, and where. One that
accepts nothing is refused, so a typo cannot pass for a check.
"""

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deluge.eval import m2_s2  # noqa: E402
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
# Stage 2's batch table; G's runs are stage 1's (2026-12-29-m2-stage2-design.md).
DESIGN_S2 = "M2 stage 2 design 6.2, and M2 stage 1 design 6.2 for G"


class Verdict(NamedTuple):
    """One subcommand: the rule it applies and where its roles are registered.
    groups are the three arms' roles, baseline first; the baseline's first
    run's first session is the platform every run must match."""
    baseline: str                        # "A0" / "G", as refusals and the note name it
    design: str                          # for refuse()
    groups: Tuple[Tuple[str, ...], ...]
    roles: Dict[str, tuple]
    role_fields: Tuple[str, ...]
    seed_roles: Tuple[Tuple[str, ...], ...]
    judge: Callable
    render: Callable
    label: str                           # what the printed outcome line starts with


VERDICTS = {
    "a2": Verdict("A0", DESIGN, (A2_A0, A2_SUM, A2_GLOB), ROLES, ROLE_FIELDS,
                  SEED_ROLES, a2_verdict, render_a2, "A2"),
    "s2": Verdict("G", DESIGN_S2, (m2_s2.S2_GLOB, m2_s2.S2_VEC, m2_s2.S2_MAT),
                  m2_s2.ROLES, m2_s2.ROLE_FIELDS, m2_s2.SEED_ROLES,
                  m2_s2.s2_verdict, m2_s2.render_s2, "S2"),
}


def shown(value) -> str:
    """A platform value as refusals print it and --accept-platform takes it."""
    return value if isinstance(value, str) else json.dumps(value)


def platform_check(root: Path, names: Sequence[str], accept: Sequence[str],
                   base_label: str = "A0"):
    """(problems, note) for the judged runs, names[0] being the baseline's
    first, named base_label in what it prints (a2's A0, s2's G). Problems:
    each field of each session's env, and each run's gpu, that differs from
    names[0]'s first session, unless accept ("FIELD=VALUE") covers it; a run
    whose platform cannot be read; an accept that covers nothing. note is the
    line the table carries: the baseline's platform, and each difference accepted."""
    problems, platforms = [], {}
    for name in names:
        path = root / name / "platform.json"
        info = json.loads(path.read_text()) if path.exists() else None
        if info is None:
            problems.append(f"{name}: no platform.json, so its software cannot be "
                            f"checked against {base_label}'s")
        elif not info.get("env"):
            problems.append(f"{name}: platform.json records no session's env")
        else:
            problems += [f"{name} session {i}: no env recorded"
                         for i, env in enumerate(info["env"], 1) if not isinstance(env, dict)]
            platforms[name] = info
    if problems:
        return problems, ""
    a0_env, a0_gpu = platforms[names[0]]["env"][0], platforms[names[0]].get("gpu")
    a0 = f"{names[0]} session 1"
    wanted = {tuple(item.partition("=")[::2]) for item in accept}
    accepted: Dict[Tuple[str, str], List[Tuple[str, Optional[int]]]] = {}

    def compare(name: str, session: Optional[int], field: str, value, expected) -> None:
        if value == expected:
            return
        if (field, shown(value)) in wanted:
            accepted.setdefault((field, shown(value)), []).append((name, session))
            return
        where = name if session is None else f"{name} session {session}"
        problems.append(f"{where}: {field} {shown(value)}, but {base_label}'s is {shown(expected)} "
                        f"({a0}); if the owner accepts the difference: "
                        f"--accept-platform {shlex.quote(f'{field}={shown(value)}')}")

    for name in names:
        for session, env in enumerate(platforms[name]["env"], 1):
            for field in sorted(set(env) | set(a0_env)):
                compare(name, session, field, env.get(field), a0_env.get(field))
        compare(name, None, "gpu", platforms[name].get("gpu"), a0_gpu)
    problems += [f"--accept-platform {field}={value}: no judged run differs from {base_label}'s "
                 f"platform that way" for field, value in sorted(wanted - set(accepted))]

    a0_values = {**a0_env, "gpu": a0_gpu}
    note = (f"Platform: every session of the nine runs ran on {base_label}'s (`{names[0]}` session 1): "
            + ", ".join(f"{field} {shown(value)}" for field, value in sorted(a0_values.items())))
    if accepted:
        note += ", except where the owner accepted a difference (--accept-platform): " + "; ".join(
            f"{field} {value}, not {base_label}'s {shown(a0_values.get(field))}, in {_places(where)}"
            for (field, value), where in accepted.items())
    return problems, note + "."


def _places(where: Sequence[Tuple[str, Optional[int]]]) -> str:
    """[(run, 2), (run, 3), (other, None)] -> "`run` sessions 2, 3; `other`"."""
    by_run: Dict[str, List[int]] = {}
    for name, session in where:
        by_run.setdefault(name, []).extend([] if session is None else [session])
    return "; ".join(f"`{name}`" + (f" session{'s' * (len(sessions) > 1)} "
                                    f"{', '.join(map(str, sessions))}" if sessions else "")
                     for name, sessions in by_run.items())


def main(argv=None, root: Path = RUNS, page: Path = PAGE) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("verdict", nargs="?", choices=tuple(VERDICTS))
    parser.add_argument("--dry-run", metavar="RUN")
    parser.add_argument("--run", action="append", default=[], metavar="ROLE=RUN",
                        help="read RUN in place of ROLE's run, e.g. "
                             "m2-a2-sum-s1=m2-a2-sum-s1-b; repeatable")
    parser.add_argument("--accept-platform", action="append", default=[],
                        metavar="FIELD=VALUE",
                        help="accept sessions whose platform FIELD is VALUE where the "
                             "baseline's (A0's, G's) differs, e.g. driver=621.10; on the "
                             "record; repeatable")
    args = parser.parse_args(argv)
    for item in args.accept_platform:
        if not all(item.partition("=")[::2]):
            parser.error(f"--accept-platform {item}: give FIELD=VALUE, as a refusal shows it")
    if args.dry_run:
        [run] = load(root, [args.dry_run])
        print(run)
        return 0
    if args.verdict is None:
        parser.error("name a verdict (a2 or s2) or pass --dry-run RUN")

    spec = VERDICTS[args.verdict]
    roles = tuple(role for group in spec.groups for role in group)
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
    platform_problems, platform_note = platform_check(
        root, [resolved[role] for role in roles], args.accept_platform, spec.baseline)
    refuse(role_problems(judged, spec.roles, spec.role_fields, spec.seed_roles)
           + data_problems(list(judged.values())) + platform_problems, spec.design)
    arms = [[judged[role] for role in group] for group in spec.groups]
    verdict = spec.judge(*arms)
    body = platform_note + "\n\n" + spec.render([run for arm in arms for run in arm], verdict)
    print(platform_note)
    print(f"{spec.label}: {verdict.outcome}")
    page.write_text(replace_block(page.read_text(), args.verdict, body, prefix="m2_verdict"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
