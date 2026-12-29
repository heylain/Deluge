"""Configuration dataclasses and invariant validation.

Importable without torch: this module is loaded by the trainer, the inference
engine and the eval harness alike, and by tooling that only wants parameter
counts.
"""

from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import yaml

CFC_PER_UNIT = 3   # the (C, C, C, A) repeating unit of spec 2


class ConfigError(ValueError):
    """A config violates an invariant that the model or kernels assume."""


def _build(cls, data: Dict[str, Any], what: str):
    """Construct a dataclass from a mapping, rejecting unknown/missing keys."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(
            f"unknown {what} key(s) {', '.join(unknown)}; "
            f"known keys are {', '.join(sorted(known))}"
        )
    missing = sorted(known - set(data))
    if missing:
        raise ConfigError(f"missing {what} key(s): {', '.join(missing)}")
    return cls(**data)


# --------------------------------------------------------------------------- #
# Mixer blocks. Spec 11 A1 pits CfC-mix against the B3 conv and B4 LRU
# baselines; each implements the same interface so the swap is a config string.
# A mixer's conv buffer holds conv_kernel - 1 tokens at inference.
# --------------------------------------------------------------------------- #

def _check_decay_split(d_inner: int, n_decay_heads: int) -> None:
    if d_inner % n_decay_heads:
        raise ConfigError(
            f"d_inner ({d_inner}) must be divisible by n_decay_heads "
            f"({n_decay_heads}): lambda is per-head and broadcasts over "
            f"d_inner // n_decay_heads channels"
        )


def _check_decay_range(a_min: float, a_max: float) -> None:
    """Spec 3: a at Delta=1 is log-uniform in [a_min, a_max] across heads.

    This init is named in the spec as the single most important stability lever,
    which is exactly why it is a config value: a=1 is state blow-up and a=0 is
    amnesia, and the stability watch-list of spec 7 tracks drift toward both.

    deluge/model/init.py reads "log-uniform" as a geometric grid of lambda over
    heads, from -ln a_max to -ln a_min (M1 design D6). That is log-uniform in
    the time constant: dev's 12 heads remember 999, 655, 429, ... 9 tokens, so
    half of them reach past 100. Spacing lambda linearly instead would give
    999, 95, 50, ... -- one long head.
    """
    if not 0 < a_min < 1:
        raise ConfigError(
            f"decay a_min ({a_min}) must be in (0, 1): it is a decay per step, "
            f"and a >= 1 cannot decay"
        )
    if not 0 < a_max < 1:
        raise ConfigError(
            f"decay a_max ({a_max}) must be in (0, 1); a = 1 is a state that "
            f"never forgets and never stabilises"
        )
    if a_min > a_max:
        raise ConfigError(f"decay a_min ({a_min}) must not exceed a_max ({a_max})")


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
class CfCMixer:
    """Delta-aware gated recurrence. Gates are input-only (ADR-0001)."""

    d_inner: int
    n_decay_heads: int
    conv_kernel: int
    delta_aware: bool
    a_min: float
    a_max: float

    def __post_init__(self) -> None:
        _check_decay_split(self.d_inner, self.n_decay_heads)
        _check_decay_range(self.a_min, self.a_max)

    @property
    def channels_per_decay_head(self) -> int:
        """Channels each lambda broadcasts over; 1 means per-channel decay."""
        return self.d_inner // self.n_decay_heads

    @property
    def state_width(self) -> int:
        return self.d_inner

    @property
    def uses_delta(self) -> bool:
        """False is the A3 control arm: MoD gaps stop advancing Delta."""
        return self.delta_aware

    def params(self, d_model: int) -> int:
        d, di, h, k = d_model, self.d_inner, self.n_decay_heads, self.conv_kernel
        return (
            d * di              # W_v
            + k * di            # depthwise conv
            + d * h + h         # W_f, b_f
            + d * di + di       # W_g, b_g (M1 design D7: starts the gate near 1)
            + di * d            # W_out
            + di                # learned h0
            + (k - 1) * di      # learned initial conv buffer
            + di                # RMSNorm over h
            + d                 # pre-norm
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


@dataclass(frozen=True)
class GatedConvMixer:
    """B3: LFM2-style double-gated short conv. No recurrent state at all."""

    d_inner: int
    conv_kernel: int

    @property
    def state_width(self) -> int:
        return 0  # nothing for a chunk summary to read

    @property
    def uses_delta(self) -> bool:
        return False

    def params(self, d_model: int) -> int:
        d, di, k = d_model, self.d_inner, self.conv_kernel
        return (
            3 * d * di          # the two gates and the candidate
            + k * di            # depthwise conv
            + di * d            # W_out
            + (k - 1) * di      # learned initial conv buffer
            + d                 # pre-norm
        )


@dataclass(frozen=True)
class LRUMixer:
    """B4: plain LRU. Decay and state, but no conv and no Delta argument."""

    d_inner: int
    n_decay_heads: int
    a_min: float
    a_max: float

    def __post_init__(self) -> None:
        _check_decay_split(self.d_inner, self.n_decay_heads)
        _check_decay_range(self.a_min, self.a_max)

    @property
    def channels_per_decay_head(self) -> int:
        return self.d_inner // self.n_decay_heads

    @property
    def state_width(self) -> int:
        return self.d_inner

    @property
    def uses_delta(self) -> bool:
        return False

    def params(self, d_model: int) -> int:
        d, di, h = d_model, self.d_inner, self.n_decay_heads
        return (
            d * di              # W_v
            + d * h + h         # W_f, b_f
            + d * di + di       # W_g, b_g
            + di * d            # W_out
            + di                # learned h0
            + di                # RMSNorm over h
            + d                 # pre-norm
        )


@dataclass(frozen=True)
class AttentionMixer:
    """Attention in the C slots: A0's matched transformer (M1 design D3).

    No fields. The heads, window and sinks are the model's, shared with the A
    slots, so an all-attention stack is one layer repeated. There is no
    params(): a mixer is costed from d_model alone, and attention needs the
    head config, so ModelConfig._mixer_layer_params costs it instead.
    """

    @property
    def state_width(self) -> int:
        return 0

    @property
    def uses_delta(self) -> bool:
        return False


MIXER_TYPES = {"cfc": CfCMixer, "cfc_v3": CfCV3Mixer, "cfc_delta": CfCDeltaMixer,
               "gated_conv": GatedConvMixer, "lru": LRUMixer,
               "attention": AttentionMixer}
MixerConfig = Union[CfCMixer, CfCV3Mixer, CfCDeltaMixer,
                    GatedConvMixer, LRUMixer, AttentionMixer]


def _build_mixer(data: Dict[str, Any]) -> MixerConfig:
    spec = dict(data)
    kind = spec.pop("type", None)
    if kind not in MIXER_TYPES:
        raise ConfigError(
            f"mixer type {kind!r} is not one of {', '.join(sorted(MIXER_TYPES))}"
        )
    return _build(MIXER_TYPES[kind], spec, f"mixer.{kind}")


# --------------------------------------------------------------------------- #
# FFN blocks. Both expose params()/active_params() so spec 8's swap-in rule is
# a config change: v2 overrides `ffn:` and nothing else.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DenseFFN:
    """SwiGLU: gate, up, down."""

    d_ff: int

    def params(self, d_model: int) -> int:
        return 3 * d_model * self.d_ff + d_model  # + pre-norm

    def active_params(self, d_model: int) -> int:
        return self.params(d_model)



@dataclass(frozen=True)
class MoEFFN:
    """Fine-grained MoE: top_k routed experts plus one always-on shared expert."""

    n_experts: int
    d_ff_expert: int
    d_ff_shared: int
    top_k: int

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= self.n_experts:
            raise ConfigError(
                f"top_k ({self.top_k}) must be between 1 and n_experts "
                f"({self.n_experts})"
            )

    def _routed(self, d_model: int, n: int) -> int:
        return n * 3 * d_model * self.d_ff_expert

    def _always_on(self, d_model: int) -> int:
        return (
            3 * d_model * self.d_ff_shared        # shared expert
            + d_model * self.n_experts            # router
            + self.n_experts                      # per-expert load-balancing bias
            + d_model                             # pre-norm
        )

    def params(self, d_model: int) -> int:
        return self._routed(d_model, self.n_experts) + self._always_on(d_model)

    def active_params(self, d_model: int) -> int:
        """Only top_k experts and the shared expert are read per token."""
        return self._routed(d_model, self.top_k) + self._always_on(d_model)



FFN_TYPES = {"dense": DenseFFN, "moe": MoEFFN}
FFNConfig = Union[DenseFFN, MoEFFN]


def _build_ffn(data: Dict[str, Any]) -> FFNConfig:
    spec = dict(data)
    kind = spec.pop("type", None)
    if kind not in FFN_TYPES:
        raise ConfigError(
            f"ffn type {kind!r} is not one of {', '.join(sorted(FFN_TYPES))}"
        )
    return _build(FFN_TYPES[kind], spec, f"ffn.{kind}")


@dataclass(frozen=True)
class MoDConfig:
    """Mixture-of-Depths. Spec 6: applied to every Nth unit's CfC-mix + FFN.

    Attention blocks never skip in v1. The train-time top-k router is
    non-causal; `threshold` belongs to the causal predictor that replaces it at
    inference, and is the tier 0/1 speed dial of spec 14.
    """

    capacity: float        # rho: fraction of tokens processed per sequence
    every_n_units: int
    threshold: float       # causal predictor cutoff at inference

    def __post_init__(self) -> None:
        if not 0 < self.capacity <= 1:
            raise ConfigError(
                f"mod capacity ({self.capacity}) must be in (0, 1]; it is the "
                f"fraction of tokens the block processes"
            )
        if self.every_n_units < 1:
            raise ConfigError(
                f"mod every_n_units ({self.every_n_units}) must be at least 1"
            )
        if not 0 <= self.threshold <= 1:
            raise ConfigError(
                f"mod threshold ({self.threshold}) must be in [0, 1]: it is "
                f"compared against a sigmoid"
            )

    def params_per_gated_block(self, d_model: int) -> int:
        """Scalar router w_r, plus a linear->sigmoid causal predictor."""
        return d_model + (d_model + 1)


@dataclass(frozen=True)
class MTPConfig:
    """Multi-token prediction head. Spec 7, ablated at A4.

    DeepSeek-style: per depth, one extra mixer + FFN block reading
    W_p [RMSNorm(x_t^L); RMSNorm(emb(x_{t+1}))], sharing the trunk's embedding
    and unembedding. The head's mixer is whatever `mixer:` says, so an A1
    baseline arm gets an MTP head built from its own mixer rather than a CfC one.

    `share_trunk_block` is the M3 question of spec 16 -- whether the head reuses
    the last trunk unit's weights instead of carrying its own -- kept as a flag
    because it has to be answered at A4 on measured acceptance rate, before the
    target run's parameter budget is fixed, and because it is impossible to
    retrofit into trained weights.
    """

    depth: int
    share_trunk_block: bool

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ConfigError(
                f"mtp depth ({self.depth}) must be at least 1; omit the `mtp:` "
                f"block entirely for no MTP head (the A0-A3 rungs of spec 11)"
            )

    def params(self, d_model: int, block_params: int) -> int:
        """Per depth: the input projection and norms, plus a block unless shared.

        W_p reads a concatenation of two d_model vectors, so it is 2*d_model^2 --
        on target v1 that is 8.4M per depth before the block, which is why
        sharing is worth measuring rather than assuming.
        """
        per_depth = 2 * d_model * d_model + 2 * d_model
        if not self.share_trunk_block:
            per_depth += block_params
        return self.depth * per_depth


@dataclass(frozen=True)
class ParamCount:
    """Parameter counts derived from a config, never from the spec tables."""

    embedding: int
    final_norm: int
    cfc: int             # the C slots, whatever their mixer -- attention included
    attention: int
    ffn: int
    ffn_active: int
    mod: int
    mtp: int
    mtp_active: int

    @property
    def total(self) -> int:
        return (self.embedding + self.final_norm + self.cfc + self.attention
                + self.ffn + self.mod + self.mtp)

    @property
    def active_total(self) -> int:
        """Params read per token; differs from total only for MoE."""
        return (self.embedding + self.final_norm + self.cfc + self.attention
                + self.ffn_active + self.mod + self.mtp_active)



@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    mixer: MixerConfig
    n_heads: int
    n_kv_heads: int
    head_dim: int
    window: int
    chunk: int
    summary_sources: Tuple[int, ...]
    global_layers: Tuple[int, ...]
    vocab_size: int
    tie_embeddings: bool
    n_units: int
    n_sink: int
    ffn: FFNConfig
    mod: Optional[MoDConfig]
    mtp: Optional[MTPConfig]

    def __post_init__(self) -> None:
        if self.window % self.chunk:
            raise ConfigError(
                f"window ({self.window}) must be a whole number of chunks "
                f"({self.chunk}): the summary boundary in the attention mask is "
                f"defined by chunks falling fully outside the window"
            )
        if self.n_heads % self.n_kv_heads:
            raise ConfigError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads "
                f"({self.n_kv_heads}) for GQA"
            )
        if self.n_heads * self.head_dim != self.d_model:
            raise ConfigError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim} = "
                f"{self.n_heads * self.head_dim}) must equal d_model "
                f"({self.d_model})"
            )
        # An empty list is legal and means window-only attention: the A0 and A1
        # rungs of spec 11, where A2 is exactly the diff that turns summaries on.
        if any(offset >= 0 for offset in self.summary_sources):
            raise ConfigError(
                f"summary_sources {self.summary_sources} must be negative offsets "
                f"relative to the attention layer: a state at offset >= 0 has not "
                f"been computed yet"
            )
        if isinstance(self.mixer, AttentionMixer) and self.summary_sources:
            raise ConfigError(
                f"mixer.type: attention takes no summary_sources (got "
                f"{self.summary_sources}): the C-slot attention layers have no "
                f"summary projections, and costing them as if they did would "
                f"break the transformer's parameter match. Set summary_sources: []"
            )
        if isinstance(self.mixer, (CfCV3Mixer, CfCDeltaMixer)) and self.summary_sources:
            raise ConfigError(
                f"v0.3 recurrent mixers take no summary_sources (got "
                f"{self.summary_sources}): chunk summaries were retired after M2 stage 1. "
                f"Set summary_sources: []"
            )
        # One attention layer per unit (block 4*i + 3), so an index is a unit.
        if any(i not in range(self.n_units) for i in self.global_layers) or (
            len(set(self.global_layers)) != len(self.global_layers)
        ):
            raise ConfigError(
                f"global_layers {self.global_layers} must be distinct indices of "
                f"attention layers, each in range(n_units) = range({self.n_units}): "
                f"there is one attention layer per unit"
            )
        if self.global_layers and self.summary_sources:
            raise ConfigError(
                f"global_layers {self.global_layers} cannot be combined with "
                f"summary_sources {self.summary_sources}: a global layer already "
                f"sees every token raw, and stage 1 tests the two paths apart"
            )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        data = dict(data)
        if "mixer" in data:
            data["mixer"] = _build_mixer(data["mixer"])
        if "ffn" in data:
            data["ffn"] = _build_ffn(data["ffn"])
        if data.get("mod") is not None:
            data["mod"] = _build(MoDConfig, data["mod"], "mod")
        if data.get("mtp") is not None:
            data["mtp"] = _build(MTPConfig, data["mtp"], "mtp")
        if "summary_sources" in data:
            data["summary_sources"] = tuple(data["summary_sources"])
        if "global_layers" in data:
            data["global_layers"] = tuple(data["global_layers"])
        return _build(cls, data, "config")

    # ---- derived shapes -------------------------------------------------- #

    @property
    def uses_summaries(self) -> bool:
        """False is window-only attention -- A0/A1; A2 is the diff that flips it."""
        return bool(self.summary_sources)

    @property
    def summary_input_dim(self) -> int:
        """Width W_sk/W_sv read: residual stream plus one CfC state per source.

        Zero when summaries are off, because then there is no W_sk/W_sv at all --
        not d_model with nothing to project.
        """
        if not self.uses_summaries:
            return 0
        return self.d_model + len(self.summary_sources) * self.mixer.state_width

    @property
    def gated_unit_indices(self) -> Tuple[int, ...]:
        """Units whose CfC-mix and FFN blocks are MoD-gated.

        Counting starts at the second unit: the first unit is never gated,
        since that is where features are still forming.
        """
        if self.mod is None:
            return ()
        step = self.mod.every_n_units
        return tuple(range(step - 1, self.n_units, step))

    @property
    def n_gated_cfc_blocks(self) -> int:
        return len(self.gated_unit_indices) * CFC_PER_UNIT

    @property
    def n_cfc_layers(self) -> int:
        return CFC_PER_UNIT * self.n_units

    @property
    def n_attention_layers(self) -> int:
        return self.n_units

    @property
    def n_blocks(self) -> int:
        """Every mixer block is followed by its own FFN."""
        return self.n_cfc_layers + self.n_attention_layers

    # ---- parameter accounting -------------------------------------------- #

    def _attention_layer_params(self) -> int:
        d, kv = self.d_model, self.n_kv_heads * self.head_dim
        q = self.n_heads * self.head_dim
        return (
            d * q                              # W_q
            + 2 * d * kv                       # W_k, W_v
            + q * d                            # W_o
            + 2 * self.summary_input_dim * kv  # W_sk, W_sv; 0 when window-only
            + 2 * self.n_sink * kv             # learned sink K/V
            + d                                # pre-norm
        )

    def _mixer_layer_params(self) -> int:
        """One C-slot mixer layer, for params() and the MTP head alike.

        mixer.params(d_model) cannot see the head config, so an attention mixer
        is costed as an attention layer -- which it is.
        """
        if isinstance(self.mixer, AttentionMixer):
            return self._attention_layer_params()
        return self.mixer.params(self.d_model)

    def _mtp_params(self, ffn_params: int) -> int:
        """MTP head params against a trunk block costed with the given FFN.

        Called twice for MoE -- once with the FFN's total and once with its
        active count -- because the head's FFN is the same block type as the
        trunk's and is routed the same way.
        """
        if self.mtp is None:
            return 0
        block = self._mixer_layer_params() + ffn_params
        return self.mtp.params(self.d_model, block)

    def params(self) -> ParamCount:
        """Derive parameter counts from this config."""
        embedding = self.vocab_size * self.d_model
        if not self.tie_embeddings:
            embedding *= 2
        return ParamCount(
            embedding=embedding,
            final_norm=self.d_model,          # the RMSNorm before the unembedding
            cfc=self.n_cfc_layers * self._mixer_layer_params(),
            attention=self.n_attention_layers * self._attention_layer_params(),
            ffn=self.n_blocks * self.ffn.params(self.d_model),
            ffn_active=self.n_blocks * self.ffn.active_params(self.d_model),
            mod=(
                0 if self.mod is None
                else self.n_gated_cfc_blocks
                * self.mod.params_per_gated_block(self.d_model)
            ),
            mtp=self._mtp_params(self.ffn.params(self.d_model)),
            mtp_active=self._mtp_params(self.ffn.active_params(self.d_model)),
        )


def _resolve(path: Path, _seen: Tuple[Path, ...] = ()) -> Dict[str, Any]:
    """Load a YAML file, applying `extends:` chains relative to each file."""
    path = path.resolve()
    if path in _seen:
        chain = " -> ".join(p.name for p in (*_seen, path))
        raise ConfigError(f"circular extends: {chain}")

    data = yaml.safe_load(path.read_text()) or {}
    parent = data.pop("extends", None)
    if parent is None:
        return data
    merged = _resolve(path.parent / parent, (*_seen, path))
    merged.update(data)
    return merged


def load_model_config(path: Union[str, Path]) -> ModelConfig:
    """Build a ModelConfig from a YAML file, following `extends:`."""
    return ModelConfig.from_dict(_resolve(Path(path)))
