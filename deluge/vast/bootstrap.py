"""What a Vast instance runs: a fixed entrypoint, the bootstrap script, and the run spec.

The tick creates each instance in args mode with `bash -c ENTRYPOINT` and the
env `{DELUGE_BOOT_B64, DELUGE_RUN_B64, HF_TOKEN, HF_DATA_TOKEN}`. ENTRYPOINT decodes
DELUGE_BOOT_B64 (render_bootstrap's script) and execs it as PID 1. The script
installs the repo at the pinned commit and runs `python3 -m deluge.vast.host`,
which decodes DELUGE_RUN_B64 (encode_spec's). Every Vast behaviour the script
relies on was observed in Task 0 (docs/vast-spike.md):

- The image has bash, timeout, tar, base64 and python3, and no git, curl or
  wget (V1). The repo comes as a GitHub tarball, installed past PEP 668 (V6).
- Every exit destroys the instance from an EXIT trap set before anything else
  (V5). Never a stop, which keeps billing disk.
- Vast restarts an exited container (V11). A start that finds the marker is a
  restart: it does no work and goes straight to the destroy.
- A stop's SIGTERM reaches PID 1 (V13), and bash runs a trap only once its
  foreground child returns (V5), so the work runs in the background.

Nothing here prints a secret: no `set -x`, and no listing of the environment.
HF_TOKEN (the bucket) and HF_DATA_TOKEN (the dataset, read-only) are their own
env vars and are never in the spec.
"""

import base64
import json
import re
import shlex

ENTRYPOINT = ('printf %s "$DELUGE_BOOT_B64" | base64 -d > /tmp/deluge-boot.sh '
              '&& exec bash /tmp/deluge-boot.sh')

SRC = "/tmp/deluge-src"
TARBALL = "/tmp/deluge-src.tar.gz"
# torch, triton and numpy come from the image; pip leaves them alone (V6).
PINS = "huggingface_hub==1.33.0 hf-xet==1.8.0"
REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")

_BOOTSTRAP = r"""# Deluge on Vast: one session of one run, as PID 1 (deluge/vast/bootstrap.py).

destroy() {
    echo "[boot] exit $?: destroying instance ${CONTAINER_ID:-unset}"
    if python3 - <<'PY'
import json, os, sys, time, urllib.error, urllib.request

url = f"https://console.vast.ai/api/v0/instances/{os.environ.get('CONTAINER_ID', '')}/"
headers = {"Authorization": "Bearer " + os.environ.get("CONTAINER_API_KEY", ""),
           "Content-Type": "application/json"}
for attempt in range(5):
    if attempt:
        time.sleep(10 * attempt)
    request = urllib.request.Request(url, data=b"{}", headers=headers, method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read(300)
        print(f"[boot] destroy {attempt + 1}: HTTP {response.status} {body!r}", flush=True)
        try:
            reply = json.loads(body)
        except ValueError:
            reply = None
        if isinstance(reply, dict) and reply.get("success") is True:
            sys.exit(0)
    except urllib.error.HTTPError as error:
        print(f"[boot] destroy {attempt + 1}: HTTP {error.code} {error.read(300)!r}", flush=True)
    except Exception as error:
        print(f"[boot] destroy {attempt + 1}: {error!r}", flush=True)
sys.exit(1)
PY
    then
        # Exiting now would only start the restart loop (V11): wait for the teardown.
        sleep 600 & wait $!
    fi
}

on_signal() {
    trap '' TERM INT HUP
    echo "[boot] got SIG$1: stopping the work, then destroying"
    if [ -n "${work_pid:-}" ]; then
        kill -TERM "$work_pid" 2>/dev/null
        local deadline=$((SECONDS + 60))
        while kill -0 "$work_pid" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do
            /bin/sleep 0.2
        done
    fi
    exit "$2"
}

trap destroy EXIT
trap 'on_signal TERM 143' TERM
trap 'on_signal INT 130' INT
trap 'on_signal HUP 129' HUP

marker=${DELUGE_MARKER:-/tmp/deluge-started}
if [ -e "$marker" ]; then
    echo "[boot] $marker exists: this start is a restart, so no work, only the destroy"
    exit 0
fi
: > "$marker" || exit 1

echo "[boot] working for at most @LIMIT@ min"
timeout --kill-after=5m @LIMIT@m bash -c @WORK@ &
work_pid=$!
wait "$work_pid"
echo "[boot] the work exited $?"
"""


def work_script(spec: dict) -> str:
    """Fetch the repo at the run's commit, install it, run the host."""
    repo, commit = spec["repo"], spec["run"]["commit"]
    # Both go into a shell script unquoted, so only these shapes are allowed.
    if not REPO_RE.fullmatch(repo) or not COMMIT_RE.fullmatch(commit):
        raise ValueError(f"repo {repo!r} or commit {commit!r} is not an owner/name and a sha")
    url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
    fetch = ("import socket, sys, urllib.request; socket.setdefaulttimeout(120); "
             "urllib.request.urlretrieve(sys.argv[1], sys.argv[2])")
    return "\n".join([
        "set -e",
        "export PYTHONUNBUFFERED=1",
        f'echo "[work] fetching {url}"',
        f'python3 -c "{fetch}" {url} {TARBALL}',
        f"mkdir -p {SRC}",
        f"tar -xzf {TARBALL} -C {SRC} --strip-components=1",
        f"python3 -m pip install --quiet --break-system-packages -e {SRC} {PINS}",
        "exec python3 -m deluge.vast.host",
        ""])


def render_bootstrap(spec: dict, limit_minutes: int) -> str:
    """The script ENTRYPOINT runs as PID 1; `timeout` hard-stops its work at the limit."""
    return (_BOOTSTRAP.replace("@LIMIT@", str(limit_minutes))
            .replace("@WORK@", shlex.quote(work_script(spec))))


def encode_spec(spec: dict) -> str:
    return base64.b64encode(json.dumps(spec, separators=(",", ":")).encode()).decode("ascii")


def decode_spec(text: str) -> dict:
    return json.loads(base64.b64decode(text, validate=True))
