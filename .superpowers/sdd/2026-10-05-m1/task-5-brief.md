### Task 5: Piece-mode data reading

Design §6.2. A token file with a `provenance.json` beside it that names `piece_len` is read in pieces: sequence i starts at `i · piece_len`, so every target stays inside its document. The file layout is that of Task 11's prep. `piece_batches` is the held-out reader that Task 10 uses.

**Files:**
- Modify: `deluge/data/stream.py`, `deluge/data/__init__.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - `deluge.data.PROVENANCE == "provenance.json"`, and `load_provenance(data_path) -> Optional[dict]`, which reads the `provenance.json` beside a token file.
  - `TokenStream(tokens, seq_len, seed, piece_len=None)`, with attributes `piece_len` and `stride`. It raises `ValueError("the data is in pieces of N tokens ...")` unless `piece_len == seq_len + 1`.
  - `TokenStream.from_path(path, seq_len, seed)` takes `piece_len` from the provenance, when there is one.
  - `piece_batches(tokens, piece_len, n_pieces: Optional[int], batch: int)` yields `(inputs, targets)`, int64 `[≤ batch, piece_len − 1]`, for pieces 0 … n − 1 in file order.

- [ ] **Step 1: Write the failing tests**

**Modify `tests/test_data.py`:**

```diff
--- a/tests/test_data.py
+++ b/tests/test_data.py
@@ -7,7 +7,7 @@ so a resumed run can jump straight to step N without replaying anything.
 import numpy as np
 import pytest
 
-from deluge.data import TokenStream, permute
+from deluge.data import TokenStream, permute, piece_batches
 
 CORPUS = np.arange(10_000, dtype=np.uint16)
 
@@ -97,3 +97,68 @@ def test_reads_a_memmapped_file(tmp_path):
     assert s.n_sequences == stream().n_sequences
     assert np.array_equal(s.batch(s.indices_for_step(0, 4))[0],
                           stream().batch(stream().indices_for_step(0, 4))[0])
+
+
+# --------------------------------------------------------------------------- #
+# Piece mode (M1 design 6.2): whole documents cut into pieces of seq_len + 1
+# --------------------------------------------------------------------------- #
+
+PIECE = 65                                   # seq_len 64 + the shifted target
+
+
+def pieces(n=10):
+    return np.arange(n * PIECE, dtype=np.uint16)
+
+
+def test_piece_mode_keeps_every_target_inside_its_piece():
+    s = TokenStream(pieces(), seq_len=64, seed=3, piece_len=PIECE)
+    for i in range(s.n_sequences):
+        inputs, targets = s.batch(np.array([i]))
+        start = s.start_of(i)
+        assert start % PIECE == 0
+        assert inputs[0, 0] == start and targets[0, -1] == start + PIECE - 1
+
+
+def test_piece_mode_reads_every_piece_once_per_epoch():
+    s = TokenStream(pieces(), seq_len=64, seed=3, piece_len=PIECE)
+    assert s.n_sequences == 10
+    assert sorted(s.start_of(i) for i in range(10)) == [i * PIECE for i in range(10)]
+
+
+def test_a_partial_final_piece_is_never_read():
+    # A truncated train.bin must not yield a sequence that runs off its end.
+    s = TokenStream(pieces()[:-7], seq_len=64, seed=3, piece_len=PIECE)
+    assert s.n_sequences == 9
+    assert max(s.start_of(i) for i in range(9)) + PIECE <= len(s.tokens)
+
+
+def test_rejects_pieces_that_do_not_fit_the_sequence_length():
+    with pytest.raises(ValueError, match="pieces of 65"):
+        TokenStream(pieces(), seq_len=32, seed=3, piece_len=PIECE)
+
+
+def test_from_path_reads_the_piece_length_from_provenance(tmp_path):
+    path = tmp_path / "train.bin"
+    pieces().tofile(path)
+    (tmp_path / "provenance.json").write_text('{"piece_len": 65}')
+    assert TokenStream.from_path(path, seq_len=64, seed=3).n_sequences == 10
+
+
+def test_without_provenance_the_stream_is_contiguous_as_before(tmp_path):
+    path = tmp_path / "tokens.bin"
+    pieces().tofile(path)
+    s = TokenStream.from_path(path, seq_len=64, seed=3)
+    assert s.piece_len is None and s.n_sequences == (650 - 1) // 64
+
+
+def test_piece_batches_reads_pieces_in_file_order():
+    batches = list(piece_batches(pieces(), PIECE, n_pieces=5, batch=2))
+    assert [len(inputs) for inputs, _ in batches] == [2, 2, 1]
+    inputs, targets = batches[2]
+    assert inputs[0, 0] == 4 * PIECE and targets[0, -1] == 5 * PIECE - 1
+    assert inputs.dtype == np.int64
+
+
+def test_piece_batches_stops_at_the_last_whole_piece():
+    assert sum(len(i) for i, _ in piece_batches(pieces()[:-1], PIECE, None, 4)) == 9
+    assert sum(len(i) for i, _ in piece_batches(pieces(), PIECE, 50, 4)) == 10
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_data.py -q`
Expected: collection error, `ImportError: cannot import name 'piece_batches' from 'deluge.data'`.

- [ ] **Step 3: Add piece mode**

**Modify `deluge/data/stream.py`:**

```diff
--- a/deluge/data/stream.py
+++ b/deluge/data/stream.py
@@ -9,10 +9,16 @@ trainer asks for step N's sequences and gets them without having touched steps
 
 numpy only, no torch: the ordering is arithmetic, and keeping it torch-free
 means the resume logic is testable without a GPU or a model.
+
+Two layouts. A token file with a provenance.json beside it that names a
+piece_len is in pieces: whole runs of seq_len + 1 tokens, each cut from one
+document (scripts/prepare_data.py long). Without one it is a single flat stream
+(synthetic data, the chain rehearsal) and sequences are cut every seq_len.
 """
 
+import json
 from pathlib import Path
-from typing import Union
+from typing import Any, Dict, Iterator, Optional, Tuple, Union
 
 import numpy as np
 
@@ -23,6 +29,16 @@ _M64 = (1 << 64) - 1
 # exceeds 65535.
 TOKEN_DTYPE = np.uint16
 
+PROVENANCE = "provenance.json"
+
+
+def load_provenance(data_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
+    """The provenance.json next to a token file, or None if there is none."""
+    path = Path(data_path).parent / PROVENANCE
+    if not path.exists():
+        return None
+    return json.loads(path.read_text())
+
 
 def _mix(x: int) -> int:
     """splitmix64 finalizer: an integer hash with good avalanche."""
@@ -72,12 +88,25 @@ class TokenStream:
     run longer than the corpus does not repeat the same order.
     """
 
-    def __init__(self, tokens: np.ndarray, seq_len: int, seed: int):
+    def __init__(self, tokens: np.ndarray, seq_len: int, seed: int,
+                 piece_len: Optional[int] = None):
         if seq_len <= 0:
             raise ValueError(f"seq_len must be positive, got {seq_len}")
-        # -1 because targets are inputs shifted by one: the last sequence needs
-        # a token after its end to predict.
-        n_sequences = (len(tokens) - 1) // seq_len
+        if piece_len is None:
+            # One flat stream. -1 because targets are inputs shifted by one:
+            # the last sequence needs a token after its end to predict.
+            stride, n_sequences = seq_len, (len(tokens) - 1) // seq_len
+        else:
+            # Pieces: stepping by the piece keeps every target inside its own
+            # document. Stepping by seq_len would take each piece's last target
+            # from the next piece. A partial piece at the end (a truncated
+            # file) is never read.
+            if piece_len != seq_len + 1:
+                raise ValueError(
+                    f"the data is in pieces of {piece_len} tokens, which hold "
+                    f"sequences of {piece_len - 1}, not seq_len {seq_len}: train "
+                    f"at seq_len {piece_len - 1}, or re-cut the data")
+            stride, n_sequences = piece_len, len(tokens) // piece_len
         if n_sequences < 1:
             raise ValueError(
                 f"corpus of {len(tokens)} tokens holds no sequence of "
@@ -86,12 +115,19 @@ class TokenStream:
         self.tokens = tokens
         self.seq_len = seq_len
         self.seed = seed
+        self.piece_len = piece_len
+        self.stride = stride
         self.n_sequences = n_sequences
 
     @classmethod
     def from_path(cls, path: Union[str, Path], seq_len: int, seed: int) -> "TokenStream":
-        """Memory-map a .bin of uint16 tokens, as written by scripts/prepare_data.py."""
-        return cls(np.memmap(path, dtype=TOKEN_DTYPE, mode="r"), seq_len, seed)
+        """Memory-map a .bin of uint16 tokens, as written by scripts/prepare_data.py.
+
+        In pieces if a provenance.json beside it names a piece_len.
+        """
+        provenance = load_provenance(path) or {}
+        return cls(np.memmap(path, dtype=TOKEN_DTYPE, mode="r"), seq_len, seed,
+                   provenance.get("piece_len"))
 
     @property
     def tokens_per_epoch(self) -> int:
@@ -100,7 +136,7 @@ class TokenStream:
     def start_of(self, global_index: int) -> int:
         """Token offset of the global_index'th sequence the run will ever see."""
         epoch, within = divmod(global_index, self.n_sequences)
-        return permute(within, self.n_sequences, _mix(self.seed + epoch)) * self.seq_len
+        return permute(within, self.n_sequences, _mix(self.seed + epoch)) * self.stride
 
     def indices_for_step(self, step: int, sequences_per_step: int) -> np.ndarray:
         """Global sequence indices making up one optimizer step.
@@ -123,3 +159,21 @@ class TokenStream:
             inputs[row] = window[:-1]
             targets[row] = window[1:]
         return inputs, targets
+
+
+def piece_batches(tokens: np.ndarray, piece_len: int, n_pieces: Optional[int],
+                  batch: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
+    """(inputs, targets) for pieces 0 .. n_pieces - 1, in file order, `batch`
+    pieces at a time; n_pieces None means every whole piece.
+
+    The held-out reader. File order, not shuffled: heldout.bin is written in
+    hash order, so its first pieces already come from a random sample of
+    documents, and the in-run evals read exactly those.
+    """
+    available = len(tokens) // piece_len
+    count = available if n_pieces is None else min(n_pieces, available)
+    for first in range(0, count, batch):
+        stop = min(first + batch, count)
+        window = np.asarray(tokens[first * piece_len: stop * piece_len],
+                            dtype=np.int64).reshape(stop - first, piece_len)
+        yield window[:, :-1], window[:, 1:]
```

**Modify `deluge/data/__init__.py`:**

```diff
--- a/deluge/data/__init__.py
+++ b/deluge/data/__init__.py
@@ -1,6 +1,8 @@
 """Corpus handling. See docs/project-structure.md for what else lands here
 (tokenizer wrapper, domain mixture, chunk-aligned packing)."""
 
-from .stream import TOKEN_DTYPE, TokenStream, permute
+from .stream import (PROVENANCE, TOKEN_DTYPE, TokenStream, load_provenance,
+                     permute, piece_batches)
 
-__all__ = ["TOKEN_DTYPE", "TokenStream", "permute"]
+__all__ = ["PROVENANCE", "TOKEN_DTYPE", "TokenStream", "load_provenance",
+           "permute", "piece_batches"]
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_data.py -q`
Expected: `31 passed`. Then `$PY -m pytest -q`: `352 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/data/stream.py deluge/data/__init__.py tests/test_data.py
git commit -F - <<'EOF'
data: piece mode, so every target stays inside its document

A provenance.json naming piece_len makes the stream step by the piece
(seq_len + 1), and a mismatch refuses to start. piece_batches reads the
held-out set in file order.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

