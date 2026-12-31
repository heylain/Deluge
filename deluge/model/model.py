"""The model: embedding, n_units x (C, C, C, A) blocks, RMSNorm, tied unembedding.

build() is the factory deluge.train calls by default (the contract is in
deluge/train/trainer.py's docstring). C slots use cfg.mixer; A slots are always
attention, the A slot of each unit in cfg.global_layers without a window (the G
arm, M2 design 5.3). Imports torch only (docs/project-structure.md principle 1).

Chunk summaries (A2, M2 design 5.1): summary_plan maps each attention block to
its source blocks, the C slots at cfg.summary_sources' offsets. forward runs a
source block through Block.forward_source, keeps its chunk-end states, and
hands them to the attention block after it. With summary_sources and
global_layers empty, the plan is empty and forward runs every block as M1 did
(tests/test_a0_identity.py).
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CFC_PER_UNIT, ConfigError, ModelConfig
from .block import Block
from .ffn import SwiGLU
from .init import STD, output_std
from .mixers import make_mixer
from .norm import RMSNorm

# Learned state rather than weights (spec 15's baked-in prompt); 2-D or 3-D,
# so the trainer's ndim rule alone would decay them toward zero. S0 is
# cfc_delta's initial matrix state [H, P, d_state] (M2 stage 2 design 5.5).
NO_DECAY_SUFFIXES = ("conv_buf0", "sink_k", "sink_v", "S0")


def plan_summaries(cfg: ModelConfig) -> Dict[int, Tuple[int, ...]]:
    """Attention block index a -> the block indices its summaries read,
    a + offset for each offset in cfg.summary_sources, in that order (a
    repeated offset is read twice). Empty without summaries. A stateless mixer
    (the gated conv) has no state to read, so its entries are empty and the
    summaries read x-hat alone, as config.py costs them."""
    if not cfg.uses_summaries:
        return {}
    unit = CFC_PER_UNIT + 1
    for offset in cfg.summary_sources:
        # The attention blocks are CFC_PER_UNIT + k * unit, and every one gets
        # summaries: a multiple of unit lands on another attention block, and
        # the first, block CFC_PER_UNIT, is the one an offset can take below 0.
        if offset % unit == 0:
            raise ConfigError(
                f"summary_sources offset {offset} is a multiple of {unit}, so it "
                f"names an attention block: a summary reads a C slot's state")
        if CFC_PER_UNIT + offset < 0:
            raise ConfigError(
                f"summary_sources offset {offset} reaches block "
                f"{CFC_PER_UNIT + offset}, before block 0, from the first "
                f"attention block ({CFC_PER_UNIT})")
    stateful = cfg.mixer.state_width > 0
    return {a: tuple(a + offset for offset in cfg.summary_sources) if stateful else ()
            for a in range(CFC_PER_UNIT, cfg.n_blocks, unit)}


class Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.mod is not None or cfg.mtp is not None:
            raise NotImplementedError(
                "MoD and MTP are M2 stages 2 and 3: this build takes mod: null "
                "and mtp: null (configs/ablations/A0_*.yaml, A1_*.yaml, A2_*.yaml)")
        if not cfg.tie_embeddings:
            raise NotImplementedError("untied embeddings: spec 2 ties them, and "
                                      "M1 builds only that")
        self.cfg = cfg
        self.summary_plan = plan_summaries(cfg)
        self._source_blocks = frozenset(s for sources in self.summary_plan.values()
                                        for s in sources)
        out_std = output_std(cfg.n_blocks)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        slots = ("C",) * CFC_PER_UNIT + ("A",)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model,
                  make_mixer(cfg, slot, out_std, slot == "A" and unit in cfg.global_layers),
                  SwiGLU(cfg.d_model, cfg.ffn, out_std))
            for unit in range(cfg.n_units) for slot in slots)
        self.norm = RMSNorm(cfg.d_model)
        nn.init.normal_(self.embed.weight, std=STD)

    def no_weight_decay(self) -> List[str]:
        """Parameter names the trainer leaves undecayed on top of its 1-D rule."""
        return [name for name, _ in self.named_parameters()
                if name.endswith(NO_DECAY_SUFFIXES)]

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor,
                reduction: str = "mean"):
        """reduction="mean": (loss, metrics), the training contract.
        reduction="none": (token_losses [B, T], stats), the eval contract. stats
        has decay_lambda [B, n_recurrent, heads] and state_rms [B, n_recurrent],
        both absent when no layer is recurrent. A leading batch dimension on
        everything, so DataParallel's gather works."""
        if reduction not in ("mean", "none"):
            raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
        stats: Dict[str, List[torch.Tensor]] = {"decay_lambda": [], "state_rms": []}
        block_stats = stats if reduction == "none" else None
        ends: Dict[int, torch.Tensor] = {}
        x = self.embed(inputs)
        for i, block in enumerate(self.blocks):
            if i in self._source_blocks:
                x, ends[i] = block.forward_source(x, block_stats, self.cfg.chunk)
            elif i in self.summary_plan:
                # A lookup, not a pop: a repeated offset reads the same state
                # twice, as config.py costs it.
                x = block(x, block_stats,
                          summary_states=[ends[s] for s in self.summary_plan[i]])
            else:
                x = block(x, block_stats)
        logits = F.linear(self.norm(x), self.embed.weight)
        # fp32 cross-entropy: an fp16 logsumexp over 32k logits loses the small
        # differences the loss is made of.
        losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                 reduction="none").view_as(targets)
        if reduction == "mean":
            return losses.mean(), {}
        if not stats["decay_lambda"]:
            return losses, {}
        return losses, {"decay_lambda": torch.stack(stats["decay_lambda"], dim=1),
                        "state_rms": torch.stack(stats["state_rms"], dim=1)}


def build(cfg: ModelConfig) -> Model:
    return Model(cfg)
