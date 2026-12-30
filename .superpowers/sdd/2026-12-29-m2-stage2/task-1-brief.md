### Task 1: Branch setup, `CfCV3Mixer` & `CfCDeltaMixer` configs, and `S2_*.yaml` ablations

**Files:**
- Modify: `deluge/config.py:42-220,408-456`
- Create: `configs/ablations/S2_cfc_v3.yaml`
- Create: `configs/ablations/S2_cfc_delta.yaml`
- Test: `tests/test_config_invariants.py`

**Interfaces:**
- Produces:
  - `CfCV3Mixer(d_inner: int, n_decay_heads: int, conv_kernel: int, delta_aware: bool, a_min: float, a_max: float, period_max: float)` (`MIXER_TYPES["cfc_v3"]`), with properties `channels_per_decay_head -> int`, `state_width -> int` (`d_inner`), `uses_delta -> bool`, and `params(d_model: int) -> int`.
  - `CfCDeltaMixer(d_inner: int, n_decay_heads: int, d_state: int, conv_kernel: int, delta_aware: bool, a_min: float, a_max: float, period_max: float)` (`MIXER_TYPES["cfc_delta"]`), with properties `channels_per_decay_head -> int`, `state_width -> int` (`d_inner * d_state`), `conv_width -> int` (`d_inner + 2 * n_decay_heads * d_state`), `uses_delta -> bool`, and `params(d_model: int) -> int`.

- [ ] **Step 1: Create branch `m2-s2` from `master`**

Run:
```bash
git checkout -b m2-s2
git status -sb
```
Expected: clean working tree on new branch `m2-s2`.

- [ ] **Step 2: Write the failing config tests in `tests/test_config_invariants.py`**

Import `CfCDeltaMixer` and `CfCV3Mixer` at the top of `tests/test_config_invariants.py`, and append:

```python
CFC_V3 = {"type": "cfc_v3", "d_inner": 1152, "n_decay_heads": 12,
          "conv_kernel": 4, "delta_aware": True, "a_min": 0.9,
          "a_max": 0.999, "period_max": 4096.0}
CFC_DELTA = {"type": "cfc_delta", "d_inner": 864, "n_decay_heads": 12,
             "d_state": 32, "conv_kernel": 4, "delta_aware": True,
             "a_min": 0.9, "a_max": 0.999, "period_max": 4096.0}


def test_accepts_cfc_v3_and_cfc_delta_configs():
    v = make_config(summary_sources=[], global_layers=[1], mixer=CFC_V3)
    m = make_config(summary_sources=[], global_layers=[1], mixer=CFC_DELTA)
    assert isinstance(v.mixer, CfCV3Mixer)
    assert isinstance(m.mixer, CfCDeltaMixer)
    assert v.mixer.channels_per_decay_head == 96
    assert m.mixer.channels_per_decay_head == 72
    assert v.mixer.state_width == 1152
    assert m.mixer.state_width == 864 * 32
    assert m.mixer.conv_width == 864 + 2 * 12 * 32


@pytest.mark.parametrize("name, total", [
    ("S2_cfc_v3", 110_183_748),
    ("S2_cfc_delta", 109_783_716),
])
def test_s2_arms_match_design_parameter_counts_and_differ_from_g_only_in_mixer(name, total):
    g = ablation("A2_global_layer")
    arm = ablation(name)
    assert arm.params().total == total
    assert abs(arm.params().total - g.params().total) / g.params().total < 0.0025
    assert dataclasses.replace(arm, mixer=g.mixer) == g


@pytest.mark.parametrize("bad_mixer, match", [
    ({**CFC_V3, "n_decay_heads": 0}, "n_decay_heads"),
    ({**CFC_V3, "d_inner": 0}, "d_inner"),
    ({**CFC_V3, "d_inner": 36}, "even"),
    ({**CFC_V3, "conv_kernel": 0}, "conv_kernel"),
    ({**CFC_V3, "period_max": 1.5}, "period_max"),
    ({**CFC_V3, "period_max": float("inf")}, "period_max"),
    ({**CFC_V3, "period_max": float("nan")}, "period_max"),
    ({**CFC_DELTA, "n_decay_heads": 0}, "n_decay_heads"),
    ({**CFC_DELTA, "d_inner": 0}, "d_inner"),
    ({**CFC_DELTA, "d_state": 0}, "d_state"),
    ({**CFC_DELTA, "d_state": 31}, "d_state"),
    ({**CFC_DELTA, "conv_kernel": 0}, "conv_kernel"),
    ({**CFC_DELTA, "period_max": 1.9}, "period_max"),
])
def test_rejects_invalid_v3_and_delta_mixer_shapes(bad_mixer, match):
    with pytest.raises(ConfigError, match=match):
        make_config(summary_sources=[], global_layers=[1], mixer=bad_mixer)


@pytest.mark.parametrize("mixer", [CFC_V3, CFC_DELTA])
def test_v3_mixers_refuse_retired_chunk_summaries(mixer):
    with pytest.raises(ConfigError, match="summary_sources"):
        make_config(summary_sources=[-1], global_layers=[], mixer=mixer)
```

- [ ] **Step 3: Run pytest to verify the new tests fail**

Run: `.venv/bin/python -m pytest -q tests/test_config_invariants.py`
Expected: FAIL with `ImportError: cannot import name 'CfCDeltaMixer' from 'deluge.config'`.

- [ ] **Step 4: Implement `CfCV3Mixer`, `CfCDeltaMixer`, and the two ablation YAML configs**

In `deluge/config.py`, import `math` at top, add validation helper `_check_v3_common`, `CfCV3Mixer`, `CfCDeltaMixer`, update `MIXER_TYPES` / `MixerConfig`, and add the `summary_sources` guard in `ModelConfig.__post_init__`:

```python
def _check_v3_common(d_inner: int, n_decay_heads: int, conv_kernel: int,
                     a_min: float, a_max: float, period_max: float) -> None:
    if n_decay_heads < 1:
        raise ConfigError(f"n_decay_heads ({n_decay_heads}) must be at least 1")
    if d_inner < n_decay_heads:
        raise ConfigError(
            f"d_inner ({d_inner}) must be at least n_decay_heads ({n_decay_heads})"
        )
    _check_decay_split(d_inner, n_decay_heads)
    _check_decay_range(a_min, a_max)
    if conv_kernel < 1:
        raise ConfigError(f"conv_kernel ({conv_kernel}) must be at least 1")
    if not (2.0 <= period_max < math.inf):
        raise ConfigError(
            f"period_max ({period_max}) must be finite and >= 2.0 (the discrete Nyquist period)"
        )


@dataclass(frozen=True)
class CfCV3Mixer:
    """v0.3 vector-state CfC: decoupled decay/write gates + 2D damped oscillators."""

    d_inner: int
    n_decay_heads: int
    conv_kernel: int
    delta_aware: bool
    a_min: float
    a_max: float
    period_max: float

    def __post_init__(self) -> None:
        _check_v3_common(self.d_inner, self.n_decay_heads, self.conv_kernel,
                         self.a_min, self.a_max, self.period_max)
        per_head = self.d_inner // self.n_decay_heads
        if per_head < 2 or per_head % 2:
            raise ConfigError(
                f"channels per head ({per_head}) must be even and >= 2 for 2D oscillator pairs"
            )

    @property
    def channels_per_decay_head(self) -> int:
        return self.d_inner // self.n_decay_heads

    @property
    def state_width(self) -> int:
        return self.d_inner

    @property
    def uses_delta(self) -> bool:
        return self.delta_aware

    def params(self, d_model: int) -> int:
        d, di, h, k = d_model, self.d_inner, self.n_decay_heads, self.conv_kernel
        return (
            d * di                  # W_v
            + k * di                # depthwise conv
            + 3 * (d * h + h)       # W_f/b_f, W_beta/b_beta, W_omega/b_omega
            + d * di + di           # W_g, b_g
            + di * d                # W_out
            + di                    # learned h0
            + (k - 1) * di          # learned conv_buf0
            + di                    # HeadRMSNorm over h
            + d                     # pre-norm
        )


@dataclass(frozen=True)
class CfCDeltaMixer:
    """v0.3 associative matrix-state CfC: continuous-time DeltaRule + 2D oscillators."""

    d_inner: int
    n_decay_heads: int
    d_state: int
    conv_kernel: int
    delta_aware: bool
    a_min: float
    a_max: float
    period_max: float

    def __post_init__(self) -> None:
        _check_v3_common(self.d_inner, self.n_decay_heads, self.conv_kernel,
                         self.a_min, self.a_max, self.period_max)
        if self.d_state < 2 or self.d_state % 2:
            raise ConfigError(
                f"d_state ({self.d_state}) must be even and >= 2 for 2D oscillator key/query pairs"
            )

    @property
    def channels_per_decay_head(self) -> int:
        return self.d_inner // self.n_decay_heads

    @property
    def conv_width(self) -> int:
        return self.d_inner + 2 * self.n_decay_heads * self.d_state

    @property
    def state_width(self) -> int:
        return self.d_inner * self.d_state

    @property
    def uses_delta(self) -> bool:
        return self.delta_aware

    def params(self, d_model: int) -> int:
        d, di, h, dk, k = (d_model, self.d_inner, self.n_decay_heads,
                           self.d_state, self.conv_kernel)
        qk = h * dk
        cw = self.conv_width
        return (
            d * di                  # W_v
            + 2 * d * qk            # W_q, W_k
            + k * cw                # fused depthwise conv over [v, q, k]
            + 3 * (d * h + h)       # W_f/b_f, W_beta/b_beta, W_omega/b_omega
            + d * di + di           # W_g, b_g
            + di * d                # W_out
            + di * dk               # learned S0 [H, P, d_state]
            + (k - 1) * cw          # learned conv_buf0
            + di                    # HeadRMSNorm over readout
            + d                     # pre-norm
        )
```

Update `MIXER_TYPES` and `MixerConfig`:
```python
MIXER_TYPES = {"cfc": CfCMixer, "cfc_v3": CfCV3Mixer, "cfc_delta": CfCDeltaMixer,
               "gated_conv": GatedConvMixer, "lru": LRUMixer,
               "attention": AttentionMixer}
MixerConfig = Union[CfCMixer, CfCV3Mixer, CfCDeltaMixer,
                    GatedConvMixer, LRUMixer, AttentionMixer]
```

In `ModelConfig.__post_init__`, right after the `AttentionMixer` `summary_sources` check:
```python
        if isinstance(self.mixer, (CfCV3Mixer, CfCDeltaMixer)) and self.summary_sources:
            raise ConfigError(
                f"v0.3 recurrent mixers take no summary_sources (got "
                f"{self.summary_sources}): chunk summaries were retired after M2 stage 1. "
                f"Set summary_sources: []"
            )
```

Create `configs/ablations/S2_cfc_v3.yaml`:
```yaml
# V: M2 stage 2 vector-state v0.3 CfC on the A2_global_layer backbone.
#
# Decoupled per-head decay lambda_t and selective write gate beta_t, plus
# Nyquist-bounded 2D damped-oscillator channels (period_max 4096). Keeps G's
# d_inner 1152 (P = 96): 110,183,748 params (+0.151% vs G's 110,017,644).
extends: A2_global_layer.yaml

mixer:
  type: cfc_v3
  d_inner: 1152
  n_decay_heads: 12
  conv_kernel: 4
  delta_aware: true
  a_min: 0.9
  a_max: 0.999
  period_max: 4096.0
```

Create `configs/ablations/S2_cfc_delta.yaml`:
```yaml
# M: M2 stage 2 associative matrix-state v0.3 CfC (DeltaRule, d_state 32) on G.
#
# Adds L2-resident continuous-time Householder associative state S [12, 72, 32]
# per C-slot (972 KiB fp32 across 9 layers). Sized to G's weight bytes via
# d_inner 864 (P = 72, multiple of 8): 109,783,716 params (-0.213% vs G).
extends: A2_global_layer.yaml

mixer:
  type: cfc_delta
  d_inner: 864
  n_decay_heads: 12
  d_state: 32
  conv_kernel: 4
  delta_aware: true
  a_min: 0.9
  a_max: 0.999
  period_max: 4096.0
```

- [ ] **Step 5: Run both test suites**

Run:
```bash
.venv/bin/python -m pytest -q
.venv-cuda/bin/python -m pytest -q
```
Expected: PASS on both suites (including `tests/test_a0_identity.py`).

- [ ] **Step 6: Commit**

```bash
git add deluge/config.py configs/ablations/S2_cfc_v3.yaml configs/ablations/S2_cfc_delta.yaml tests/test_config_invariants.py
git commit -m "m2: cfc_v3 and cfc_delta config schema and S2 ablation configs"
```

---

