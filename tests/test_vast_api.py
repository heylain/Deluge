"""The vastai CLI wrapper, against a fake runner and Task 0's fixtures: no network."""

import json
import subprocess
from pathlib import Path

import pytest

from deluge.vast.api import Instance, Offer, VastCLI, VastError
from deluge.vast.queue import load_config

FIXTURES = Path(__file__).parent / "fixtures" / "vast"
CONFIG_PATH = Path(__file__).parents[1] / "configs" / "vast" / "vast.yaml"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def instance_rows():
    """show_instances.json as `show instances` lists it: no _note, no destroyed record."""
    return [v for k, v in fixture("show_instances").items()
            if k != "_note" and not k.startswith("destroyed")]


class FakeRunner:
    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls = []
        self.kwargs = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        self.kwargs.append(kwargs)
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


def cli(payload=None, **kw):
    stdout = kw.pop("stdout", json.dumps(payload) if payload is not None else "")
    runner = FakeRunner(stdout=stdout, **kw)
    return VastCLI(runner=runner), runner


def test_balance_reads_credit():
    vast, runner = cli(fixture("show_user"))
    assert vast.balance() == 18.0
    assert runner.calls[0] == ["vastai", "show", "user", "--raw"]


def test_offers_parse_and_sort_by_dph():
    rows = fixture("search_offers")
    rows[0], rows[2] = dict(rows[2], dph_total=0.05), dict(rows[0], dph_total=0.30)
    vast, _ = cli(rows)
    offers = vast.offers("RTX 5070 Ti", 1, load_config(CONFIG_PATH))
    assert all(isinstance(o, Offer) for o in offers)
    assert [o.dph for o in offers] == sorted(o.dph for o in offers)
    assert offers[0] == Offer(id=rows[0]["id"], dph=0.05, machine_id=rows[0]["machine_id"],
                              gpu_name="RTX 5070 Ti", num_gpus=1)


def test_offers_query_has_every_filter():
    vast, runner = cli(fixture("search_offers"))
    vast.offers("RTX 5070 Ti", 1, load_config(CONFIG_PATH))
    argv = runner.calls[0]
    assert argv[:3] == ["vastai", "search", "offers"]
    assert argv[3] == (
        "gpu_name=RTX_5070_Ti num_gpus=1 verified=true rentable=true reliability>0.98 "
        "cuda_max_good>=13.0 cpu_arch=amd64 gpu_display_active=false duration>=1 "
        "inet_down_cost<=0.01 inet_up_cost<=0.01 disk_space>=40 geolocation notin [CN]")
    assert argv[4:] == ["--storage", "40", "-o", "dph_total", "--raw"]


def test_offers_join_several_geolocations_without_spaces():
    vast, runner = cli([])
    config = dict(load_config(CONFIG_PATH), exclude_geolocations=["CN", "RU"])
    vast.offers("RTX 5070 Ti", 1, config)
    assert runner.calls[0][3].endswith("geolocation notin [CN,RU]")


def test_instances_map_every_fixture_status():
    rows = instance_rows()
    by_state = {}
    vast, _ = cli(rows)
    for inst in vast.instances("spike"):
        by_state.setdefault(inst.status, 0)
        by_state[inst.status] += 1
    # provisioning + loading -> loading; running; stopping + stopped -> stopped
    assert by_state == {"loading": 2, "running": 1, "stopped": 2}

    def status_of(**fields):
        row = dict(rows[2], label="spike-x", **fields)
        return cli([row])[0].instances("spike")[0].status

    assert status_of(actual_status="unknown") == "offline"
    assert status_of(actual_status="offline") == "offline"
    assert status_of(actual_status="exited") == "exited"
    assert status_of(actual_status="created") == "loading"
    assert status_of(actual_status="rebooting") == "loading"
    assert status_of(actual_status="something-new") == "unknown"
    assert status_of(actual_status="running", cur_state="stopped") == "stopped"
    assert status_of(actual_status="running", intended_status="stopped") == "stopped"


def test_instances_filter_by_label_dash_prefix():
    rows = [dict(instance_rows()[2], id=i, label=label)
            for i, label in enumerate(["deluge-a", "spike-a", "delugex-a", "deluge", None])]
    vast, runner = cli(rows)
    got = vast.instances("deluge")
    assert [i.label for i in got] == ["deluge-a"]
    assert isinstance(got[0], Instance)
    assert runner.calls[0] == ["vastai", "show", "instances", "--raw"]


def test_create_argv_is_args_mode():
    vast, runner = cli(fixture("create_instance"))
    new = vast.create(45957837, "img@sha256:abc", 40, "deluge-x",
                      {"HF_TOKEN": "hf_abc+/=", "RUN": "x"}, "echo hi; exit 0")
    assert new == 63428615
    argv = runner.calls[0]
    assert argv[:4] == ["vastai", "create", "instance", "45957837"]
    assert "--cancel-unavail" in argv
    assert "--raw" in argv and argv.index("--raw") < argv.index("--args")
    assert argv[argv.index("--image") + 1] == "img@sha256:abc"
    assert argv[argv.index("--disk") + 1] == "40"
    assert argv[argv.index("--label") + 1] == "deluge-x"
    assert argv[argv.index("--env") + 1] == "-e HF_TOKEN=hf_abc+/= -e RUN=x"
    assert argv[-5:] == ["--entrypoint", "bash", "--args", "-c", "echo hi; exit 0"]


def test_create_refuses_bad_env_without_calling_cli():
    vast, runner = cli(fixture("create_instance"))
    for env in ({"BIG": "x" * 31_000}, {"A": "has space"}, {"A": 'q"uote'},
                {"A": "q'uote"}, {"A": "back\\slash"}):
        with pytest.raises(VastError):
            vast.create(1, "img", 40, "deluge-x", env, "true")
    assert runner.calls == []


def test_create_never_leaks_instance_api_key(capsys):
    secret = "fake-instance-key-123"
    vast, _ = cli({**fixture("create_instance"), "instance_api_key": secret})
    vast.create(1, "img", 40, "deluge-x", {}, "true")
    out = capsys.readouterr()
    assert secret not in out.out + out.err

    vast, _ = cli({"success": True, "instance_api_key": secret})
    with pytest.raises(VastError) as err:
        vast.create(1, "img", 40, "deluge-x", {}, "true")
    assert secret not in str(err.value)


def test_destroy_passes_yes_and_closes_stdin():
    vast, runner = cli(stdout="")
    assert vast.destroy(63428615) is None
    assert runner.calls[0] == ["vastai", "destroy", "instance", "63428615", "-y", "--raw"]
    assert runner.kwargs[0]["stdin"] == subprocess.DEVNULL
    assert runner.kwargs[0]["capture_output"] is True and runner.kwargs[0]["text"] is True
    assert "env" not in runner.kwargs[0]


def test_api_error_on_stderr_raises():
    vast, _ = cli(stdout="", stderr=json.dumps(fixture("error")["no_login"]) + "\n")
    with pytest.raises(VastError, match="403"):
        vast.balance()


def test_api_error_on_stderr_raises_for_destroy_too():
    vast, _ = cli(stdout="", stderr=json.dumps(fixture("error")["no_login"]))
    with pytest.raises(VastError, match="403"):
        vast.destroy(1)


def test_nonzero_exit_raises():
    vast, _ = cli(stdout="", returncode=1, stderr="connection refused")
    with pytest.raises(VastError, match="connection refused"):
        vast.balance()


def test_empty_stdout_raises_where_body_expected():
    for call in (lambda v: v.balance(),
                 lambda v: v.instances("deluge"),
                 lambda v: v.offers("RTX 5070 Ti", 1, load_config(CONFIG_PATH)),
                 lambda v: v.create(1, "img", 40, "deluge-x", {}, "true")):
        vast, _ = cli(stdout="")
        with pytest.raises(VastError):
            call(vast)
    vast, _ = cli(stdout="not json")
    with pytest.raises(VastError):
        vast.balance()


def test_key_never_in_argv(monkeypatch):
    key = "sekrit-key-value"
    monkeypatch.setenv("VAST_API_KEY", key)
    vast, runner = cli(fixture("create_instance"))
    vast.create(1, "img", 40, "deluge-x", {"A": "b"}, "true")
    vast.destroy(1)
    for argv in runner.calls:
        assert not any(key in part for part in argv)
        assert "--api-key" not in argv


def test_key_redacted_from_errors(monkeypatch):
    key = "sekrit-key-value"
    monkeypatch.setenv("VAST_API_KEY", key)
    vast, _ = cli(stdout="", returncode=1, stderr=f"bad request with {key} in it")
    with pytest.raises(VastError) as err:
        vast.balance()
    assert key not in str(err.value) and "***" in str(err.value)


def test_instances_never_expose_env():
    token = "hf_FAKE_TOKEN_VALUE"
    rows = [dict(instance_rows()[2], extra_env=[["HF_TOKEN", token]],
                 onstart="export HF_TOKEN=" + token)]
    vast, _ = cli(rows)
    assert token not in repr(vast.instances("spike"))
