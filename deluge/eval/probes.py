"""Probes for M2's reported measures (stage 1 and stage 2 design 8): not part of a rule.

The passkey probe, the context curve and the attention-mass split (stage 1),
and the two-write key-overwrite probe, the clamped global layer and the v0.3
gate telemetry (stage 2), as functions of a model and token arrays, so they
are tested on tiny models and stubs (tests/test_probes.py) and run on the
exported checkpoints by scripts/m2_a2_analysis.py and scripts/m2_s2_analysis.py.
They take no precision argument: the caller picks the device, eval mode and
autocast. Imports torch and numpy only (docs/project-structure.md principle 1).

The model contract is the evaluator's: model(inputs, targets, "none") returns
(token losses [B, T], stats).
"""

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

DIGITS = 5


def passkey_trial(haystack: np.ndarray, digit_ids: Sequence[int], key_prefix: Sequence[int],
                  key_suffix: Sequence[int], query: Sequence[int], distance: int,
                  with_key: bool, length: int = 4096
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(inputs [length], targets [length], answer [5]) for one passkey trial.

    Of a length + 1 token sequence, the last len(query) + 5 are query +
    digit_ids, so the answer digits are the targets at answer, the positions
    length - 5 .. length - 1. With with_key, the block key_prefix + digit_ids
    + key_suffix sits so that its first digit is distance tokens before the
    answer's first digit. haystack fills every other position in order from
    haystack[0], so the tokens before the key block are the same with and
    without it.

    Raises ValueError if the key block does not fit between position 0 and
    the query -- with or without the key, so a control trial exists only at a
    distance its key trial does -- or if the haystack is too short."""
    digit_ids, query = list(digit_ids), list(query)
    if len(digit_ids) != DIGITS:
        raise ValueError(f"a key has {DIGITS} digits, got {len(digit_ids)}")
    block = [*key_prefix, *digit_ids, *key_suffix]
    tail = query + digit_ids
    query_start = length + 1 - len(tail)
    # The answer's first digit is token length + 1 - 5 of the sequence.
    start = (length + 1 - DIGITS) - distance - len(key_prefix)
    if start < 0 or start + len(block) > query_start:
        raise ValueError(
            f"a key block of {len(block)} tokens whose first digit is {distance} tokens "
            f"before the answer does not fit between position 0 and the query, which "
            f"starts at {query_start}")
    fill = query_start - (len(block) if with_key else 0)
    if len(haystack) < fill:
        raise ValueError(f"the haystack has {len(haystack)} tokens; this trial needs {fill}")
    hay = np.asarray(haystack[:fill], dtype=np.int64)
    body = np.concatenate([hay[:start], block, hay[start:]]) if with_key else hay
    sequence = np.concatenate([body, tail]).astype(np.int64)
    return sequence[:-1], sequence[1:], np.arange(length - DIGITS, length)


def answer_logprob(model, inputs: torch.Tensor, targets: torch.Tensor,
                   answer: torch.Tensor) -> torch.Tensor:
    """[B]: per trial, the summed log-probability of the targets at the answer
    positions (answer [5], shared, or [B, 5]), without grad."""
    with torch.no_grad():
        losses, _ = model(inputs, targets, "none")
    answer = answer.to(losses.device)
    if answer.dim() == 1:
        answer = answer.expand(len(inputs), -1)
    return -losses.float().gather(1, answer).sum(1)


def passkey_gain(model, haystacks: np.ndarray, digits: np.ndarray, key_prefix: Sequence[int],
                 key_suffix: Sequence[int], query: Sequence[int], distance: int, batch: int,
                 device) -> float:
    """Nats per digit the key buys: over trials i (haystack haystacks[i],
    digit ids digits[i]), the mean of (log p of the answer with the key
    - log p without) / 5."""
    if len(digits) != len(haystacks):
        raise ValueError(f"{len(haystacks)} haystacks but {len(digits)} keys")
    total = 0.0
    for first in range(0, len(haystacks), batch):
        logp = {}
        for with_key in (True, False):
            trials = [passkey_trial(h, d, key_prefix, key_suffix, query, distance, with_key)
                      for h, d in zip(haystacks[first:first + batch], digits[first:first + batch])]
            inputs, targets, answer = (torch.from_numpy(np.stack(part)).to(device)
                                       for part in zip(*trials))
            logp[with_key] = answer_logprob(model, inputs, targets, answer)
        total += (logp[True] - logp[False]).double().sum().item()
    return total / (DIGITS * len(haystacks))


def context_losses(model, pieces: np.ndarray, contexts: Sequence[int],
                   target_start: int = 3584, batch: int = 4) -> Dict[int, float]:
    """K -> the mean loss on positions [target_start, P - 1) of pieces of P
    tokens, given only the K tokens before target_start: each piece is cut to
    its window [target_start - K, P), whose length need not be a whole number
    of chunks."""
    device = next(model.parameters()).device
    targets = pieces.shape[1] - 1 - target_start
    if targets < 1:
        raise ValueError(f"pieces of {pieces.shape[1]} tokens have no position at or "
                         f"after {target_start} to predict")
    out = {}
    with torch.no_grad():
        for k in contexts:
            if not 0 <= k <= target_start:
                raise ValueError(f"context {k} is not between 0 and target_start "
                                 f"({target_start})")
            total = 0.0
            for first in range(0, len(pieces), batch):
                window = np.ascontiguousarray(pieces[first:first + batch, target_start - k:],
                                              dtype=np.int64)
                window = torch.from_numpy(window).to(device)
                losses, _ = model(window[:, :-1], window[:, 1:], "none")
                # Loss j predicts piece position target_start - k + j.
                total += losses[:, k:].double().sum().item()
            out[k] = total / (len(pieces) * targets)
    return out


def attention_mass(model, inputs: torch.Tensor, queries: slice) -> List[Dict[str, float]]:
    """Per attention layer, in block order: the fraction of attention
    probability on "sinks", "summaries", "window" (raw tokens t - W < s <= t)
    and "far" (raw tokens s <= t - W, which only a full layer sees), mean over
    the batch, the heads and the query rows. W is the model config's window,
    also on a full layer, whose own window is None.

    One forward; a forward pre-hook on each attention module captures its
    input and summary_states (a keyword, on summary layers only), which
    attention_probs then turns into the weights for the query rows."""
    layers = [m for m in model.modules() if hasattr(m, "attention_probs")]
    window = model.cfg.window
    captured: List[tuple] = []

    def capture(module, args, kwargs):
        captured.append((module, args[0], kwargs.get("summary_states")))

    hooks = [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in layers]
    try:
        with torch.no_grad():
            model(inputs, torch.zeros_like(inputs), "none")    # the losses are not used
    finally:
        for hook in hooks:
            hook.remove()

    out = []
    with torch.no_grad():
        for module, x, summary_states in captured:
            probs = module.attention_probs(x, summary_states, queries)
            time = x.shape[1]
            n_summaries = probs.shape[-1] - module.n_sink - time
            t = torch.arange(time, device=x.device)
            in_window = t[None, :] > t[queries][:, None] - window       # [rows, keys]
            tokens = probs[..., module.n_sink + n_summaries:]
            mass = {"sinks": probs[..., :module.n_sink].sum(-1),
                    "summaries": probs[..., module.n_sink:module.n_sink + n_summaries].sum(-1),
                    "window": tokens.masked_fill(~in_window, 0).sum(-1),
                    "far": tokens.masked_fill(in_window, 0).sum(-1)}
            out.append({key: value.mean().item() for key, value in mass.items()})
    return out


# ---- M2 stage 2 (design 8) --------------------------------------------------- #

@contextmanager
def clamped_attention_windows(model, window: int) -> Iterator[None]:
    """Inside the block, every global attention layer (window None) attends
    only within window, as the windowed layers do; every window is put back
    on the way out, also on an error. Stage 2's clamped measures: with block
    8's far lookup masked off, what reaches far context is the recurrent state
    alone. Attention reads its window at forward time, so no mask is cached."""
    layers = [m for m in model.modules() if hasattr(m, "attention_probs")]
    saved = [layer.window for layer in layers]
    try:
        for layer in layers:
            if layer.window is None:
                layer.window = window
        yield
    finally:
        for layer, original in zip(layers, saved):
            layer.window = original


def overwrite_trial(
    haystack: np.ndarray,
    stale_ids: Sequence[int],
    updated_ids: Sequence[int],
    first_prefix: Sequence[int],
    first_suffix: Sequence[int],
    update_prefix: Sequence[int],
    update_suffix: Sequence[int],
    query: Sequence[int],
    d_first: int,
    d_update: int,
    with_keys: bool,
    answer_ids: Sequence[int],
    length: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(inputs [length], targets [length], answer [5]) for one two-write trial.

    passkey_trial with two writes to one key: the first block, first_prefix +
    stale_ids + first_suffix, has its first digit d_first tokens before the
    answer's first digit; the update block, update_prefix + updated_ids +
    update_suffix, d_update < d_first tokens before it. The answer scored is
    answer_ids (updated_ids for log p(updated), stale_ids for log p(stale)),
    after query. Without with_keys, haystack alone precedes the query; the
    haystack fills every other position in order from haystack[0], so the
    tokens before the first block are the same either way.

    Raises ValueError if d_first <= d_update, or if the blocks overlap or do
    not fit between position 0 and the query -- with or without the keys, so a
    control exists only where its keyed trial does -- or if the haystack is
    too short."""
    stale_ids, updated_ids, answer_ids, query = (
        list(stale_ids), list(updated_ids), list(answer_ids), list(query))
    if any(len(ids) != DIGITS for ids in (stale_ids, updated_ids, answer_ids)):
        raise ValueError(f"keys and answer must each have {DIGITS} digits")
    if d_first <= d_update:
        raise ValueError(f"d_first ({d_first}) must exceed d_update ({d_update}): the "
                         f"update is the later write")
    block1 = [*first_prefix, *stale_ids, *first_suffix]
    block2 = [*update_prefix, *updated_ids, *update_suffix]
    tail = query + answer_ids
    query_start = length + 1 - len(tail)
    # The answer's first digit is token length + 1 - 5 of the sequence.
    ans_first = length + 1 - DIGITS
    start1 = ans_first - d_first - len(first_prefix)
    start2 = ans_first - d_update - len(update_prefix)
    if start1 < 0 or start1 + len(block1) > start2 or start2 + len(block2) > query_start:
        raise ValueError(
            f"blocks at d_first={d_first} ([{start1}, {start1 + len(block1)})) and "
            f"d_update={d_update} ([{start2}, {start2 + len(block2)})) overlap or do not "
            f"fit before the query, which starts at {query_start}")
    fill = query_start - (len(block1) + len(block2) if with_keys else 0)
    if len(haystack) < fill:
        raise ValueError(f"the haystack has {len(haystack)} tokens; this trial needs {fill}")
    hay = np.asarray(haystack[:fill], dtype=np.int64)
    if with_keys:
        gap = start2 - (start1 + len(block1))
        body = np.concatenate([hay[:start1], block1, hay[start1:start1 + gap],
                               block2, hay[start1 + gap:]])
    else:
        body = hay
    sequence = np.concatenate([body, tail]).astype(np.int64)
    return sequence[:-1], sequence[1:], np.arange(length - DIGITS, length)


def overwrite_gains(
    model,
    haystacks: np.ndarray,
    stale_digits: np.ndarray,
    updated_digits: np.ndarray,
    first_prefix: Sequence[int],
    first_suffix: Sequence[int],
    update_prefix: Sequence[int],
    update_suffix: Sequence[int],
    query: Sequence[int],
    d_first: int,
    d_update: int,
    batch: int,
    device,
) -> Tuple[float, float, float]:
    """(gain_updated, gain_stale, gain_updated - gain_stale), nats per digit.

    Over trials i: (log p of the answer with both writes - log p without
    either) / 5, once with the updated digits as the answer and once with the
    stale ones. Amnesia reads (0, 0), linear superposition (+c, +c), and a
    write that erases the stale value (+c, 0)."""
    n = len(haystacks)
    if len(stale_digits) != n or len(updated_digits) != n:
        raise ValueError(f"{n} haystacks but {len(stale_digits)} stale and "
                         f"{len(updated_digits)} updated keys")
    totals = {"updated": 0.0, "stale": 0.0}
    for first in range(0, n, batch):
        sl = slice(first, first + batch)
        for label, answers in (("updated", updated_digits[sl]), ("stale", stale_digits[sl])):
            logp = {}
            for with_keys in (True, False):
                trials = [overwrite_trial(h, s, u, first_prefix, first_suffix, update_prefix,
                                          update_suffix, query, d_first, d_update, with_keys, a)
                          for h, s, u, a in zip(haystacks[sl], stale_digits[sl],
                                                updated_digits[sl], answers)]
                inputs, targets, answer = (torch.from_numpy(np.stack(part)).to(device)
                                           for part in zip(*trials))
                logp[with_keys] = answer_logprob(model, inputs, targets, answer)
            totals[label] += (logp[True] - logp[False]).double().sum().item()
    gain_updated = totals["updated"] / (DIGITS * n)
    gain_stale = totals["stale"] / (DIGITS * n)
    return gain_updated, gain_stale, gain_updated - gain_stale


GATE_KEYS = ("a_mean", "beta_mean", "beta_p95", "corr_beta_a", "corr_beta_a_head",
             "gamma_abs_mean", "gamma_abs_p95", "omega_bias_abs")
# Below this variance a correlation is undefined, and reads 0.
_FLAT = 1e-12


def gate_telemetry(model, inputs: torch.Tensor,
                   batch: Optional[int] = None) -> List[Dict[str, Optional[float]]]:
    """Per recurrent layer, in block order, over every token of inputs and
    every head: a_mean, the mean decay a = exp(-lambda); and on a v0.3 mixer
    (one with write_gate), the write gate's beta_mean and beta_p95, its
    Pearson correlation with a -- corr_beta_a pooled over tokens and heads,
    corr_beta_a_head within each head over tokens, then averaged over the
    heads -- the oscillator velocity's |gamma| mean and p95, and
    omega_bias_abs, the mean |tanh(b_omega)|. v0.2's CfC (G) has none of
    those: None.

    The pooled correlation mixes the head grid (at init beta = sqrt(1 - a^2)
    head by head, so it starts near -1) with each head's token-to-token
    coupling; the per-head one is the decoupling alone. inputs is run batch
    rows at a time (all at once if batch is None), and the statistics are of
    all the tokens together, so they do not depend on batch.

    A forward pre-hook on each recurrent mixer reads its pre-normed input and
    computes the gates from it then, in the forward's autocast; the losses of
    the forward are not used."""
    layers = [m for m in model.modules() if hasattr(m, "decay")]
    gates: Dict[int, Dict[str, List[torch.Tensor]]] = {i: {} for i in range(len(layers))}

    def capturing(index: int):
        def capture(module, args):
            x = args[0]
            found = {"a": torch.exp(-module.decay(x))}
            if hasattr(module, "write_gate"):
                found["beta"] = module.write_gate(x)
                found["gamma"] = module.velocity(x).abs()
            for name, value in found.items():
                gates[index].setdefault(name, []).append(value.float().flatten(0, -2).cpu())
        return capture

    hooks = [layer.register_forward_pre_hook(capturing(i)) for i, layer in enumerate(layers)]
    step = batch or len(inputs)
    try:
        with torch.no_grad():
            for first in range(0, len(inputs), step):
                part = inputs[first:first + step]
                model(part, torch.zeros_like(part), "none")
    finally:
        for hook in hooks:
            hook.remove()

    out: List[Dict[str, Optional[float]]] = []
    for layer, found in zip(layers, gates.values()):
        a = torch.cat(found["a"]).double()                       # [tokens, heads]
        entry: Dict[str, Optional[float]] = dict.fromkeys(GATE_KEYS)
        entry["a_mean"] = a.mean().item()
        if "beta" in found:
            beta = torch.cat(found["beta"]).double()
            gamma = torch.cat(found["gamma"]).double()
            per_head = [_pearson(beta[:, h], a[:, h]) for h in range(a.shape[1])]
            defined = [r for r in per_head if r is not None]
            pooled = _pearson(beta.flatten(), a.flatten())
            entry.update({
                "beta_mean": beta.mean().item(),
                "beta_p95": float(np.quantile(beta.numpy(), 0.95)),
                "corr_beta_a": 0.0 if pooled is None else pooled,
                "corr_beta_a_head": float(np.mean(defined)) if defined else 0.0,
                "gamma_abs_mean": gamma.mean().item(),
                "gamma_abs_p95": float(np.quantile(gamma.numpy(), 0.95)),
                "omega_bias_abs": torch.tanh(layer.W_omega.bias.detach().float())
                                       .abs().mean().item(),
            })
        out.append(entry)
    return out


def _pearson(x: torch.Tensor, y: torch.Tensor) -> Optional[float]:
    """Pearson's r of two 1-D float64 tensors; None if either is flat."""
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy = dx.pow(2).sum().item(), dy.pow(2).sum().item()
    if sxx < _FLAT * len(x) or syy < _FLAT * len(y):
        return None
    return (dx * dy).sum().item() / (sxx * syy) ** 0.5
