"""The bootstrap each Vast instance runs as PID 1, run here under bash with stub commands."""

import base64
import os
import re
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest

from deluge.vast import bootstrap
from deluge.vast.api import MAX_ENV_CHARS

COMMIT = "5a53a68" + "0" * 33
TOKEN = "hf_FakeTokenThatMustNeverBeRendered0123"


def make_spec(**extra):
    run = {"name": "m1-a0-cfc-s1", "model": "configs/model/m1-a0-cfc.yaml",
           "train": "configs/train/m1.yaml", "data": "HeyLain/deluge-long4k:train.bin",
           "gpu": "RTX 5070 Ti", "num_gpus": 1, "micro_batch": 2, "hours": 3.9,
           "export": True, "model_impl": "deluge.model:build", "commit": COMMIT,
           "run_id": "m1-a0-cfc-s1@2026-12-01T00:07:00Z"}
    return {"run": run, "session": 1, "first": True, "repo": "heylain/Deluge",
            "scratch_bucket": "HeyLain/deluge-scratch", "data_repo": "HeyLain/deluge-long4k",
            "machine_id": 28078, "upload_minutes": 30, "deadline_minutes": 448, **extra}


def top_level(text):
    """The script's top-level command lines: no blanks, comments or function bodies."""
    lines, in_function = [], False
    for line in text.splitlines():
        if in_function:
            in_function = line != "}"
        elif re.fullmatch(r"\w+\(\) \{", line):
            in_function = True
        elif line.strip() and not line.lstrip().startswith("#"):
            lines.append(line)
    return lines


def function_body(text, name):
    match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}$", text, re.M | re.S)
    assert match, f"no function {name}"
    return match.group(1)


# Records its name and arguments, one call per line: %q keeps the work's newlines escaped.
STUB = '#!/bin/bash\n{ printf %s "${0##*/}"; printf " %q" "$@"; echo; } >> "$CALLS"\n'


@pytest.fixture
def box(tmp_path):
    """A rendered bootstrap, stubs for timeout, python3 and sleep, a calls file, a marker."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("timeout", "python3", "sleep"):
        (stubs / name).write_text(STUB + "exit 0\n")
        (stubs / name).chmod(0o755)
    script = tmp_path / "boot.sh"
    script.write_text(bootstrap.render_bootstrap(make_spec(), 600))
    calls = tmp_path / "calls"
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "CALLS": str(calls),
           "DELUGE_MARKER": str(tmp_path / "marker")}
    return SimpleNamespace(stubs=stubs, script=script, calls=calls, env=env,
                           marker=tmp_path / "marker")


def called(box):
    """The stubbed commands run so far, by name."""
    if not box.calls.exists():
        return []
    return [line.split()[0] for line in box.calls.read_text().splitlines()]


def test_bootstrap_destroys_on_every_exit():
    text = bootstrap.render_bootstrap(make_spec(), 600)
    first = top_level(text)[0]
    match = re.fullmatch(r"trap (\w+) EXIT", first)
    assert match, f"the first command is {first!r}, not the EXIT trap"
    handler = function_body(text, match.group(1))
    assert "https://console.vast.ai/api/v0/instances/" in handler
    assert 'method="DELETE"' in handler and 'data=b"{}"' in handler
    assert "CONTAINER_ID" in handler
    assert '"Authorization": "Bearer " + os.environ' in handler
    assert "CONTAINER_API_KEY" in handler
    assert "range(5)" in handler and '.get("success") is True' in handler
    assert "sleep 600 & wait $!" in handler


def test_restarted_container_never_trains_twice(box):
    first = subprocess.run(["bash", str(box.script)], env=box.env, capture_output=True,
                           text=True, timeout=20)
    assert called(box) == ["timeout", "python3", "sleep"], first.stdout + first.stderr
    assert box.marker.exists()

    box.calls.unlink()
    second = subprocess.run(["bash", str(box.script)], env=box.env, capture_output=True,
                            text=True, timeout=20)
    assert called(box) == ["python3", "sleep"], second.stdout + second.stderr
    assert "restart" in second.stdout


def test_sigterm_during_work_destroys_promptly(box):
    (box.stubs / "timeout").write_text(STUB + "exec /bin/sleep 30\n")
    proc = subprocess.Popen(["bash", str(box.script)], env=box.env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        began = time.monotonic()
        while "timeout" not in called(box):
            assert proc.poll() is None and time.monotonic() - began < 5, "the work never started"
            time.sleep(0.02)
        proc.send_signal(signal.SIGTERM)
        sent = time.monotonic()
        proc.wait(timeout=5)
        assert time.monotonic() - sent < 5
        assert called(box) == ["timeout", "python3", "sleep"]
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()


def test_bootstrap_wraps_work_in_timeout_with_limit():
    for limit in (600, 468):
        text = bootstrap.render_bootstrap(make_spec(), limit)
        start = text.index(f"timeout --kill-after=5m {limit}m bash -c '")
        rest = text[start:]
        # In the background, then waited on: a foreground child would hold back the TERM trap.
        assert re.match(r"timeout [^\n]*'.*?' &\nwork_pid=\$!\nwait \"\$work_pid\"\n", rest,
                        re.S)
    work = bootstrap.work_script(make_spec())
    assert f"https://github.com/heylain/Deluge/archive/{COMMIT}.tar.gz" in work
    assert "tar " in work and "python3 -m deluge.vast.host" in work


def test_bootstrap_uses_only_tools_the_image_has():
    text = bootstrap.render_bootstrap(make_spec(), 600)
    assert not re.search(r"\b(git|curl|wget)\b", text)
    (install,) = [line for line in text.splitlines() if "pip install" in line]
    assert "--break-system-packages" in install
    assert "huggingface_hub==1.33.0" in install and "hf-xet==1.8.0" in install
    assert "[train]" not in install


def test_bootstrap_has_no_secret_values():
    spec = make_spec(hf_token=TOKEN)
    spec["run"]["note"] = TOKEN
    text = bootstrap.render_bootstrap(spec, 600)
    assert TOKEN not in text
    assert not re.search(r"set -x|\bprintenv\b|\benv\b", text)
    for line in text.splitlines():
        if re.search(r"\b(echo|printf)\b", line):
            assert not re.search(r"CONTAINER_API_KEY|JUPYTER_TOKEN|OPEN_BUTTON_TOKEN|HF_TOKEN",
                                 line), line


def test_bootstrap_fits_the_env_limit():
    spec = make_spec()
    boot = base64.b64encode(bootstrap.render_bootstrap(spec, 468).encode()).decode()
    assert len(boot) + len(bootstrap.encode_spec(spec)) + 100 < MAX_ENV_CHARS


def test_entrypoint_runs_the_bootstrap(tmp_path):
    # The one change: the script lands in tmp_path, not the shared /tmp.
    assert bootstrap.ENTRYPOINT.count("/tmp/deluge-boot.sh") == 2
    entrypoint = bootstrap.ENTRYPOINT.replace("/tmp/deluge-boot.sh", str(tmp_path / "boot.sh"))
    wrote = tmp_path / "wrote"
    script = f'printf ok > "{wrote}"\n'
    env = {**os.environ, "DELUGE_BOOT_B64": base64.b64encode(script.encode()).decode()}
    subprocess.run(["bash", "-c", entrypoint], env=env, check=True, timeout=10)
    assert wrote.read_text() == "ok"


def test_spec_roundtrips_through_base64():
    spec = make_spec()
    encoded = bootstrap.encode_spec(spec)
    assert re.fullmatch(r"[A-Za-z0-9+/=]+", encoded)    # no space or quote for the CLI's --env
    assert bootstrap.decode_spec(encoded) == spec


def test_bash_syntax_is_valid(tmp_path):
    for name, text in [("boot.sh", bootstrap.render_bootstrap(make_spec(), 600)),
                       ("work.sh", bootstrap.work_script(make_spec()))]:
        path = tmp_path / name
        path.write_text(text)
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
