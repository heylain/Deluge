"""Slot mixers, one per config `mixer.type` (deluge/config.py MIXER_TYPES)."""

from torch import nn

from ...config import (AttentionMixer, CfCDeltaMixer, CfCMixer, CfCV3Mixer,
                       GatedConvMixer, LRUMixer, ModelConfig)
from .attention import Attention
from .cfc import CfC
from .cfc_delta import CfCDelta
from .cfc_v3 import CfCV3
from .gated_conv import GatedConv
from .lru import LRU

__all__ = ["Attention", "CfC", "CfCDelta", "CfCV3", "GatedConv", "LRU", "make_mixer"]


def make_mixer(cfg: ModelConfig, slot: str, out_std: float,
               full: bool = False) -> nn.Module:
    """The mixer for a "C" slot (cfg.mixer) or an "A" slot (always attention).
    full: attention over the whole sequence, no window (the global layer, M2
    design 5.3); only an attention mixer has a window to drop."""
    mixer = cfg.mixer if slot == "C" else AttentionMixer()
    if full and not isinstance(mixer, AttentionMixer):
        raise ValueError(f"full applies to attention only, not to {mixer!r}")
    if isinstance(mixer, CfCMixer):
        return CfC(cfg.d_model, mixer, out_std)
    if isinstance(mixer, CfCV3Mixer):
        return CfCV3(cfg.d_model, mixer, out_std)
    if isinstance(mixer, CfCDeltaMixer):
        return CfCDelta(cfg.d_model, mixer, out_std)
    if isinstance(mixer, LRUMixer):
        return LRU(cfg.d_model, mixer, out_std)
    if isinstance(mixer, GatedConvMixer):
        return GatedConv(cfg.d_model, mixer, out_std)
    if isinstance(mixer, AttentionMixer):
        return Attention(cfg, out_std, full)
    raise TypeError(f"no module for mixer config {mixer!r}")
