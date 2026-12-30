"""Copy a task brief's code blocks into the repo exactly as the plan wrote them.

The plan's blocks were replayed in a scratch clone: Create blocks are whole
files, Modify blocks are unified diffs against the file as the previous task
left it. Retyping them invites drift; this applies them byte for byte.

usage (from the repo root, with any python):
  block.py BRIEF list                  every block: step, kind, path
  block.py BRIEF apply STEP            apply every block in step STEP, in order
  block.py BRIEF show STEP PATH        print one block verbatim

A Modify block that `git apply` rejects exits 1 and changes nothing more:
report BLOCKED with the error rather than merging by hand.
"""

import re
import subprocess
import sys
from pathlib import Path

OP_RE = re.compile(r"\*\*(Create|Modify) `([^`]+)`:\*\*\n\n(`{3,4})(\w*)\n(.*?)\n\3\n", re.S)
STEP_RE = re.compile(r"^- \[ \] \*\*Step (\d+)[^*]*\*\*", re.M)


def blocks(brief):
    body = Path(brief).read_text()
    marks = [(m.start(), int(m.group(1))) for m in STEP_RE.finditer(body)]
    for i, (start, step) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(body)
        for m in OP_RE.finditer(body[start:end]):
            kind, path, _fence, _lang, content = m.groups()
            yield step, kind, path, content


def apply(kind, path, content):
    if kind == "Create":
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content + "\n")
        return
    r = subprocess.run(["git", "apply", "-"], input=content + "\n", text=True,
                       capture_output=True)
    if r.returncode:
        sys.exit(f"git apply failed for {path}:\n{r.stderr}")


def main(argv):
    brief, command, *rest = argv
    found = list(blocks(brief))
    if command == "list":
        for step, kind, path, content in found:
            print(f"step {step}: {kind} {path} ({content.count(chr(10)) + 1} lines)")
    elif command == "apply":
        step = int(rest[0])
        chosen = [b for b in found if b[0] == step]
        if not chosen:
            sys.exit(f"step {step} has no Create or Modify block")
        for _, kind, path, content in chosen:
            apply(kind, path, content)
            print(f"{'created' if kind == 'Create' else 'patched'} {path}")
    elif command == "show":
        step, path = int(rest[0]), rest[1]
        chosen = [b for b in found if b[0] == step and b[2] == path]
        if len(chosen) != 1:
            sys.exit(f"{len(chosen)} blocks for {path} in step {step}")
        print(chosen[0][3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
