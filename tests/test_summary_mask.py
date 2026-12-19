"""The chunk-summary mask against its rule in words (design 5.2, S7).

Query t sees the sinks always, token s iff t - W < s <= t, and summary j iff
every token of chunk j has left the window. The oracle below loops over t, s
and j from that sentence and shares no code with summary_mask. The grid covers
T not a whole number of chunks (37), W = C (24, 8, 8), W >= T (16, 32) and
T < C (5: no summary columns at all).
"""

import pytest
import torch

from deluge.model.mixers.attention import summary_mask, summary_positions

GRID = [(40, 16, 8, 2), (37, 16, 8, 1), (24, 8, 8, 2), (64, 16, 4, 3), (16, 32, 8, 2),
        (5, 16, 8, 2)]


@pytest.mark.parametrize("time,window,chunk,n_sink", GRID)
def test_the_mask_follows_the_rule_in_words(time, window, chunk, n_sink):
    mask = summary_mask(time, n_sink, window, chunk, torch.device("cpu"))
    n = time // chunk
    assert mask.shape == (time, n_sink + n + time)
    for t in range(time):
        assert mask[t, :n_sink].all()
        for s in range(time):
            assert bool(mask[t, n_sink + n + s]) == (t - window < s <= t)
        for j in range(n):
            wholly_before = all(s <= t - window for s in range(j * chunk, (j + 1) * chunk))
            assert bool(mask[t, n_sink + j]) == wholly_before


@pytest.mark.parametrize("time,window,chunk,n_sink", GRID)
def test_every_past_token_is_seen_at_most_once_and_never_the_future(time, window, chunk, n_sink):
    mask = summary_mask(time, n_sink, window, chunk, torch.device("cpu"))
    n = time // chunk
    assert mask.shape == (time, n_sink + n + time)
    assert mask[:, :n_sink].all()
    for t in range(time):
        raw = [s for s in range(time) if mask[t, n_sink + n + s]]
        assert all(s <= t for s in raw)
        summarised = [s for j in range(n) if mask[t, n_sink + j]
                      for s in range(j * chunk, (j + 1) * chunk)]
        assert all(s <= t for s in summarised)
        assert len(raw) + len(summarised) == len(set(raw) | set(summarised))
        unseen = sorted(set(range(t + 1)) - set(raw) - set(summarised))
        # Only the chunk straddling the window's trailing edge may be unseen.
        assert len(unseen) <= chunk - 1
        assert all(s // chunk == unseen[0] // chunk for s in unseen)


def test_a_chunk_is_summarised_as_soon_as_it_leaves_the_window():
    # Design S7: chunk 0 (tokens 0-7) leaves a 16-token window at t = 23.
    mask = summary_mask(40, 2, 16, 8, torch.device("cpu"))
    assert not mask[22, 2] and mask[23, 2]


def test_a_ragged_tail_gets_no_summary():
    assert summary_positions(37, 8, torch.device("cpu")).tolist() == [7, 15, 23, 31]
