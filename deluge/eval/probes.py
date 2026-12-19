"""Probes for M2 stage 1's reported measures (design 8): not part of the rule.

The passkey probe, the context curve and the attention-mass split, as
functions of a model and token arrays, so they are tested on tiny models and
stubs (tests/test_probes.py) and run on the exported checkpoints by
scripts/m2_a2_analysis.py. They take no precision argument: the caller picks
the device, eval mode and autocast. Imports torch and numpy only
(docs/project-structure.md principle 1).

The model contract is the evaluator's: model(inputs, targets, "none") returns
(token losses [B, T], stats).
"""

from typing import Dict, List, Sequence, Tuple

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
