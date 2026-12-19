"""Attention for the A slots, and for every slot of A0's matched transformer.

Spec 5: GQA with RoPE (theta 1M) on Q and K, a sliding window W, and n_sink
learned, position-free K/V pairs per KV head that every query sees. A full
layer (the G arm's global layer, M2 design 5.3) has no window: W is the
whole sequence.

Chunk summaries (A2, M2 design 5.1) are on when the config names
summary_sources. Each complete chunk j of C tokens gets one K/V pair per KV
head, W_sk and W_sv applied to its last position p_j = (j+1) C - 1: the
block's pre-normed input there, concatenated with each source CfC layer's
norm_h(h). The key is RoPE'd at p_j, in the tokens' frame; the value is not.
A ragged tail shorter than C gets no summary. With summaries off, no
summary weight exists and nothing on the window-only path changes: M2 reuses
M1's A0 runs on the premise that A0 computes bit for bit what it did
(tests/test_a0_identity.py).

The mask is explicit booleans over the keys [sinks, summaries, tokens]: the
sinks always, the window band t - W < s <= t, and summary j iff
p_j <= t - W, that is, iff chunk j lies wholly before the window. Spec 5
first wrote p_j < t - W, which hid a whole chunk from the one query at
t = p_j + W (M2 design S7). What stays unseen is the chunk straddling the
window's trailing edge, up to C - 1 tokens: no token is counted twice.
SDPA's is_causal cannot express the mask -- with the sinks prepended its
top-left alignment is off by n_sink -- and an explicit mask gives up causal
block-skipping, so every layer costs the full T^2 (the M1 design's throughput
guesses assume that).

On CUDA, SDPA is pinned to the memory-efficient backend. The math fallback
would materialise [T, n_keys] scores for every head and sequence; pinned,
an unsupported case fails loudly instead. The pin is the global backend switch,
set once, not the sdpa_kernel context manager: DataParallel runs its replicas
in threads, and one thread leaving the context would restore the default
backends under the other mid-call.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import ModelConfig
from ..init import STD, normal_
from ..rope import apply_rope, rope_angles

_pinned = False


def _pin_memory_efficient_backend() -> None:
    global _pinned
    if _pinned:
        return
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    _pinned = True
    print("[model] attention: SDPA pinned to the memory-efficient backend")


def attention_mask(time: int, n_sink: int, window: int,
                   device: torch.device) -> torch.Tensor:
    """[time, n_sink + time] booleans, True where query t may attend."""
    t = torch.arange(time, device=device)[:, None]
    s = torch.arange(time, device=device)[None, :]
    band = (s <= t) & (s > t - window)
    sinks = torch.ones(time, n_sink, dtype=torch.bool, device=device)
    return torch.cat([sinks, band], dim=1)


def summary_positions(time: int, chunk: int, device: torch.device) -> torch.Tensor:
    """[time // chunk] longs, p_j = (j+1) chunk - 1: the last token of each
    complete chunk. A ragged tail gets none, as it has not ended yet."""
    return torch.arange(1, time // chunk + 1, device=device) * chunk - 1


def summary_mask(time: int, n_sink: int, window: int, chunk: int,
                 device: torch.device) -> torch.Tensor:
    """[time, n_sink + time // chunk + time] booleans over [sinks, summaries,
    tokens], True where query t may attend. Summary j is visible iff
    p_j <= t - window: its chunk's last token, so all of it, has left the
    window (design S7)."""
    t = torch.arange(time, device=device)[:, None]
    summaries = summary_positions(time, chunk, device)[None, :] <= t - window
    plain = attention_mask(time, n_sink, window, device)
    return torch.cat([plain[:, :n_sink], summaries, plain[:, n_sink:]], dim=1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, out_std: float = STD, full: bool = False):
        super().__init__()
        if full and cfg.uses_summaries:
            raise ValueError(
                f"a full layer takes no chunk summaries (summary_sources "
                f"{cfg.summary_sources}): it already sees every token raw, and a "
                f"summary visible past a window it does not have is undefined")
        self.out_std = out_std
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim, self.window, self.n_sink = cfg.head_dim, cfg.window, cfg.n_sink
        if full:
            self.window = None                     # the whole sequence
        q, kv = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
        # nn.Linear draws from the global RNG as it is built, so the order of
        # construction is part of what a seed reproduces: the summary weights
        # come after W_o, and A0 builds none.
        self.W_q = nn.Linear(cfg.d_model, q, bias=False)
        self.W_k = nn.Linear(cfg.d_model, kv, bias=False)
        self.W_v = nn.Linear(cfg.d_model, kv, bias=False)
        self.W_o = nn.Linear(q, cfg.d_model, bias=False)
        if cfg.uses_summaries:
            self.chunk = cfg.chunk
            self.W_sk = nn.Linear(cfg.summary_input_dim, kv, bias=False)
            self.W_sv = nn.Linear(cfg.summary_input_dim, kv, bias=False)
        self.sink_k = nn.Parameter(torch.zeros(cfg.n_kv_heads, cfg.n_sink, cfg.head_dim))
        self.sink_v = nn.Parameter(torch.zeros(cfg.n_kv_heads, cfg.n_sink, cfg.head_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear in (self.W_q, self.W_k, self.W_v):
            normal_(linear, STD)
        normal_(self.W_o, self.out_std)
        if hasattr(self, "W_sk"):                  # as W_k and W_v (design 5.1)
            normal_(self.W_sk, STD)
            normal_(self.W_sv, STD)
        with torch.no_grad():
            self.sink_k.zero_()
            self.sink_v.zero_()

    def forward(self, x, state=None, delta=None, summary_states=None):
        """summary_states: with summaries on, one [B, T // chunk, width]
        tensor per summary source that has a state (an empty list if none
        has); with them off, None."""
        if state is not None:
            raise ValueError("attention carries no state in M1: its KV cache is "
                             "the decode engine's (M4)")
        if delta is not None:
            raise ValueError("attention takes no Delta")
        batch, time, _ = x.shape
        q, k, v, mask = self._qkv_mask(x, summary_states)
        if x.is_cuda:
            _pin_memory_efficient_backend()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.W_o(y.transpose(1, 2).reshape(batch, time, -1)), None

    def attention_probs(self, x, summary_states=None,
                        queries: slice = slice(None)) -> torch.Tensor:
        """softmax(q k^T / sqrt(d) + mask) for the query rows in queries,
        [B, n_heads, rows, n_keys] in fp32, keys ordered as the mask's. Eval
        only, for the attention-mass measure: forward never builds these.
        q and the mask are cut to queries before the product, as all 4,096
        rows of a dev sequence would take ~0.8 GB per layer."""
        q, k, _, mask = self._qkv_mask(x, summary_states)
        q, mask = q[:, :, queries], mask[queries]
        # Off autocast, which would run the product in fp16 whatever .float() says.
        with torch.autocast(x.device.type, enabled=False):
            scores = q.float() @ k.float().transpose(-2, -1) / math.sqrt(self.head_dim)
            return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)

    def _qkv_mask(self, x, summary_states):
        """(q, k, v, mask) as SDPA takes them, the KV heads already expanded.
        Without summaries this is M1's op sequence exactly."""
        if hasattr(self, "W_sk") and summary_states is None:
            raise ValueError("this layer has chunk summaries, so it needs "
                             "summary_states: one [B, T // chunk, width] tensor per "
                             "summary source with a state ([] if none has one)")
        if not hasattr(self, "W_sk") and summary_states is not None:
            raise ValueError("this layer has no chunk summaries (summary_sources "
                             "is empty), so it takes no summary_states")
        batch, time, _ = x.shape
        q = self.W_q(x).view(batch, time, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rope_angles(torch.arange(time, device=x.device), self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        summary_k, summary_v = [], []              # between the sinks and the tokens
        if summary_states is not None:
            ends = summary_positions(time, self.chunk, x.device)
            u = torch.cat([x[:, ends], *(s.to(x.dtype) for s in summary_states)], dim=-1)
            shape = (batch, len(ends), self.n_kv_heads, self.head_dim)
            sk = self.W_sk(u).view(shape).transpose(1, 2)
            # RoPE at p_j, the tokens' frame; values, as the tokens', get none.
            summary_k = [apply_rope(sk, *rope_angles(ends, self.head_dim))]
            summary_v = [self.W_sv(u).view(shape).transpose(1, 2)]
        # The sinks carry no RoPE: they are position-free (spec 5).
        k = torch.cat([self.sink_k.to(k.dtype).expand(batch, -1, -1, -1), *summary_k, k], dim=2)
        v = torch.cat([self.sink_v.to(v.dtype).expand(batch, -1, -1, -1), *summary_v, v], dim=2)
        group = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        if summary_states is None:
            window = time if self.window is None else self.window
            mask = attention_mask(time, self.n_sink, window, x.device)
        else:
            mask = summary_mask(time, self.n_sink, self.window, self.chunk, x.device)
        return q, k, v, mask
