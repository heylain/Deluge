"""One block: a pre-norm residual mixer, then a pre-norm residual FFN (spec 2).

    x = x + mixer(norm1(x))
    x = x + ffn(norm2(x))

The two norms are what config.py counts as each mixer's and FFN's "pre-norm".

With chunk summaries on (A2, M2 design 5.1) a block plays one of two extra
parts, and the model's forward wires them: a source block (a recurrent C slot
named by summary_sources) runs forward_source, which also returns its
chunk-end states; an attention block takes them through forward's
summary_states. Every other block, and every block of a model without
summaries, runs forward with no summary_states, M1's ops exactly.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .norm import RMSNorm
from .state import MixerState


class Block(nn.Module):
    def __init__(self, d_model: int, mixer: nn.Module, ffn: nn.Module):
        super().__init__()
        self.norm1, self.mixer = RMSNorm(d_model), mixer
        self.norm2, self.ffn = RMSNorm(d_model), ffn

    @property
    def recurrent(self) -> bool:
        return hasattr(self.mixer, "decay")

    def forward(self, x: torch.Tensor,
                stats: Optional[Dict[str, List[torch.Tensor]]] = None,
                summary_states: Optional[Sequence[torch.Tensor]] = None) -> torch.Tensor:
        """stats, when given, collects the monitors of a recurrent mixer:
        decay_lambda [batch, heads], the mean lambda over the sequence, and
        state_rms [batch], the RMS of h at the last position (over every
        element, for a matrix state too).

        summary_states goes to an attention mixer with summaries on, always as
        the keyword: the attention-mass measure's forward pre-hooks read it
        from the call's kwargs. None (every other block) calls the mixer
        without it."""
        normed = self.norm1(x)
        if summary_states is None:
            y, state = self.mixer(normed)
        else:
            y, state = self.mixer(normed, summary_states=summary_states)
        return self._finish(x, normed, y, state, stats)

    def forward_source(self, x: torch.Tensor,
                       stats: Optional[Dict[str, List[torch.Tensor]]],
                       every: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """forward for a summary source: (the block's output, the mixer's
        norm_h(h) at the end of each complete chunk of every tokens,
        [B, T // every, d_inner]). The same residual, FFN and stats as forward:
        the stability rule judges a source layer like any other."""
        normed = self.norm1(x)
        y, state, ends = self.mixer.forward_with_summaries(normed, every)
        return self._finish(x, normed, y, state, stats), ends

    def _finish(self, x: torch.Tensor, normed: torch.Tensor, y: torch.Tensor,
                state: Optional[MixerState],
                stats: Optional[Dict[str, List[torch.Tensor]]]) -> torch.Tensor:
        if stats is not None and self.recurrent:
            # decay() again rather than a side channel out of forward(): one
            # [d_model, heads] matmul, and only on the eval path.
            stats["decay_lambda"].append(self.mixer.decay(normed).mean(dim=1))
            # flatten(1): every element of the state, so a [B, d_inner] vector
            # state reduces exactly as before and a [B, H, P, d_state] matrix too.
            stats["state_rms"].append(state.h.float().flatten(1).pow(2).mean(dim=-1).sqrt())
        x = x + y
        return x + self.ffn(self.norm2(x))
