### Task 11: Long-document data prep

Design §6.1. The decisions live in `deluge/data/prep.py`, which is numpy-only and tested with a one-token-per-character fake tokenizer. Those decisions are:
- what qualifies;
- how a document becomes pieces;
- the blake2b split;
- heldout.bin's digest order;
- the yield estimate and the pre-filter calibration.

`scripts/prepare_data.py` becomes three subcommands that wire parquet and the tokenizer into them. `scripts/kaggle_prep.py` renders the Kaggle CPU kernel that runs `long`. Nothing here touches the network in tests. Task 16 runs it for real.

**Files:**
- Create: `deluge/data/prep.py`, `scripts/kaggle_prep.py`
- Modify: `scripts/prepare_data.py`
- Test: `tests/test_prep.py`, `tests/test_prep_scripts.py`

**Interfaces:**
- Consumes: `TOKEN_DTYPE` and `PROVENANCE` (Task 5); in tests, `TokenStream` and `piece_batches`.
- Produces:
  - `prep.PIECE_LEN == 4097`, `HELDOUT_PERCENT == 1`, `TRAIN == "train.bin"`, `HELDOUT == "heldout.bin"` and `SPLIT_RULE`.
  - `text_digest(text) -> bytes` (blake2b, 16 bytes) and `is_heldout(digest) -> bool`.
  - `cut_pieces(ids, piece_len) -> uint16 [n, piece_len]`.
  - `yield_estimate(gpt2_counts, ratio, prefilter)` and `calibrate_ratio(gpt2_counts, counts, quantile=0.999)`, which returns `{"ratio", "prefilter", ...}`.
  - `prepare_long(batches, encode, prefilter, train_tokens, out, provenance, piece_len=PIECE_LEN)`, which writes `train.bin`, `heldout.bin` and `provenance.json` (with `piece_len`) and returns the provenance.
  - `prepare_data.py measure|long|stream`, and `kaggle_prep.render(dest, owner, commit, prep_args)`.

- [ ] **Step 1: Write the failing tests**

**Create `tests/test_prep.py`:**

```python
"""Long-document data prep (M1 design 6.1), with a fake tokenizer and no network."""

import hashlib
import json

import numpy as np
import pytest

from deluge.data import TokenStream, piece_batches
from deluge.data.prep import (PIECE_LEN, calibrate_ratio, cut_pieces, is_heldout,
                              prepare_long, text_digest, yield_estimate)

SMALL = 9          # a tiny piece length, so test documents stay short


def encode(texts):
    """One token per character: a document of n characters is n tokens."""
    return [[ord(c) % 1000 for c in text] for text in texts]


def documents(n, length, seed=0):
    rng = np.random.default_rng(seed)
    return ["".join(chr(97 + x) for x in rng.integers(0, 26, size=length)) for _ in range(n)]


def run(tmp_path, texts, prefilter=0, train_tokens=10**9, counts=None):
    counts = counts if counts is not None else [len(t) for t in texts]
    batches = [(texts[i:i + 7], counts[i:i + 7]) for i in range(0, len(texts), 7)]
    return prepare_long(batches, encode, prefilter, train_tokens, tmp_path,
                        {"dataset": "fake"}, piece_len=SMALL)


def test_the_piece_is_one_sequence_of_4096_plus_its_target():
    assert PIECE_LEN == 4096 + 1


def test_the_split_hashes_the_text_with_blake2b():
    digest = text_digest("a document")
    assert digest == hashlib.blake2b(b"a document", digest_size=16).digest()
    assert is_heldout(digest) == (int.from_bytes(digest, "big") % 100 < 1)


def test_about_one_percent_is_held_out():
    held = sum(is_heldout(text_digest(f"doc {i}")) for i in range(20_000))
    assert 140 <= held <= 260


def test_cut_pieces_drops_the_remainder_and_short_documents():
    assert cut_pieces(list(range(20)), 9).tolist() == [list(range(9)), list(range(9, 18))]
    assert cut_pieces(list(range(8)), 9).shape == (0, 9)
    assert cut_pieces(list(range(9)), 9).shape == (1, 9)     # exactly one piece


def test_duplicates_land_on_the_same_side(tmp_path):
    texts = documents(300, 20) * 2
    record = run(tmp_path, texts)
    assert record["documents"]["heldout"] % 2 == 0
    assert record["documents"]["train"] % 2 == 0


def test_heldout_is_written_in_digest_order(tmp_path):
    texts = documents(3000, 20)
    run(tmp_path, texts)
    held = sorted((text_digest(t), t) for t in texts if is_heldout(text_digest(t)))
    expected = np.concatenate([cut_pieces(encode([t])[0], SMALL).ravel() for _, t in held])
    assert np.array_equal(np.fromfile(tmp_path / "heldout.bin", dtype=np.uint16), expected)


def test_the_output_reads_back_in_piece_mode(tmp_path):
    record = run(tmp_path, documents(500, 30))
    stream = TokenStream.from_path(tmp_path / "train.bin", seq_len=SMALL - 1, seed=0)
    assert stream.n_sequences * SMALL == record["tokens"]["train"]
    heldout = np.fromfile(tmp_path / "heldout.bin", dtype=np.uint16)
    assert sum(len(i) for i, _ in piece_batches(heldout, SMALL, None, 8)) * SMALL == len(heldout)
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    assert provenance["piece_len"] == SMALL and provenance["dataset"] == "fake"
    assert provenance["bytes"]["train.bin"] == 2 * record["tokens"]["train"]


def test_documents_under_one_piece_are_counted_and_dropped(tmp_path):
    # Review focus: the GPT-2 pre-filter is loose, so a document can pass it
    # and still tokenize to less than one piece.
    texts = documents(10, 5) + documents(10, 9, seed=1)
    record = run(tmp_path, texts)
    assert record["documents"]["prefiltered"] == 20
    assert record["documents"]["qualifying"] == 10


def test_the_prefilter_keeps_short_documents_from_the_tokenizer(tmp_path):
    seen = []

    def spy(texts):
        seen.extend(texts)
        return encode(texts)

    texts = documents(10, 30)
    prepare_long([(texts, [100] * 5 + [10] * 5)], spy, 50, 10**9, tmp_path,
                 {}, piece_len=SMALL)
    assert seen == texts[:5]


def test_stops_once_train_holds_the_target(tmp_path):
    record = run(tmp_path, documents(1000, 30), train_tokens=900)
    assert 900 <= record["tokens"]["train"] < 900 + 30
    assert record["documents"]["read"] < 1000


def test_the_yield_estimate_counts_whole_converted_pieces():
    estimate = yield_estimate(np.array([1000, 4000, 9000]), ratio=1.1, prefilter=3000)
    # 4000 * 1.1 = 4400 -> 1 piece; 9000 * 1.1 = 9900 -> 2 pieces.
    assert estimate == {"documents": 3, "prefiltered": 2, "qualifying": 2,
                        "pieces": 3, "tokens": 3 * PIECE_LEN}


def test_calibration_sets_a_loose_prefilter():
    gpt2 = [1000, 2000, 3000, 4000]
    ours = [1100, 2200, 3300, 6000]           # the last document runs at 1.5
    result = calibrate_ratio(gpt2, ours, quantile=1.0)
    assert result["ratio"] == pytest.approx(12600 / 10000)
    assert result["prefilter"] == int(4097 / 1.5) // 100 * 100 == 2700
```

**Create `tests/test_prep_scripts.py`:**

```python
"""The data-prep command lines: argument wiring only, no network."""

import ast
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import kaggle_prep  # noqa: E402
import prepare_data  # noqa: E402


def test_prepare_data_has_the_three_modes(capsys):
    with pytest.raises(SystemExit) as exit_:
        prepare_data.main(["--help"])
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    assert all(mode in out for mode in ("measure", "long", "stream"))


def test_the_long_mode_needs_a_prefilter_and_a_target():
    with pytest.raises(SystemExit):
        prepare_data.main(["long", "--dataset", "d", "--files", "f", "--tokenizer", "t",
                           "--out", "o"])


def test_the_prep_kernel_is_a_private_cpu_kernel_with_internet(tmp_path):
    kaggle_prep.main(["--owner", "heylaine", "--commit", "abc123", "--dir", str(tmp_path),
                      "--", "--dataset", "HuggingFaceFW/fineweb-edu", "--prefilter", "2700"])
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["id"] == "heylaine/deluge-prep-long4k" and meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_internet"] is True
    code = (tmp_path / "prep_kernel.py").read_text()
    ast.parse(code)
    params = json.loads(ast.literal_eval(code.split("json.loads(")[1].split(")\n")[0]))
    assert params["commit"] == "abc123"
    assert params["args"] == ["--dataset", "HuggingFaceFW/fineweb-edu", "--prefilter", "2700"]
    assert '"--out", "/kaggle/working"' in code


def test_the_prep_kernel_owns_the_output_directory(tmp_path):
    with pytest.raises(ValueError, match="--out"):
        kaggle_prep.render(tmp_path, "o", "c", ["--out", "/elsewhere"])
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_prep.py tests/test_prep_scripts.py -q`
Expected: collection errors, `ModuleNotFoundError: No module named 'deluge.data.prep'` and `No module named 'kaggle_prep'`.

- [ ] **Step 3: Write the prep module and the scripts**

**Create `deluge/data/prep.py`:**

```python
"""Long-document data preparation, the decisions (M1 design 6.1).

scripts/prepare_data.py does the I/O: the parquet shards, the tokenizer, the
files. What decides the contents of a token file lives here and is testable
without a network: which documents qualify, how a document becomes pieces,
which side of the split it lands on, and the order heldout.bin is written in.

  - A piece is PIECE_LEN = 4097 tokens, one document's, never two:
    TokenStream.batch reads seq_len + 1 tokens, so a 4096-token piece would take
    each document's last target from the next document.
  - A document is cut into whole pieces and the remainder dropped.
  - The split hashes the document's text (blake2b, never Python's salted
    hash()): stable across re-runs, and exact duplicates -- FineWeb is not
    deduplicated across dumps -- land on the same side.
  - heldout.bin is written in digest order, so any prefix of it is a random
    sample of documents. The in-run evals read its first 488 pieces.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .stream import PROVENANCE, TOKEN_DTYPE

PIECE_LEN = 4097
HELDOUT_PERCENT = 1
TRAIN, HELDOUT = "train.bin", "heldout.bin"
SPLIT_RULE = ("blake2b(text utf-8, digest_size=16) as a big-endian integer, "
              "mod 100 < 1: heldout, else train; heldout.bin in digest order")


def text_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def is_heldout(digest: bytes) -> bool:
    return int.from_bytes(digest, "big") % 100 < HELDOUT_PERCENT


def cut_pieces(ids: Sequence[int], piece_len: int = PIECE_LEN) -> np.ndarray:
    """[n, piece_len] whole pieces, in order; the remainder is dropped."""
    n = len(ids) // piece_len
    return np.asarray(ids[: n * piece_len], dtype=TOKEN_DTYPE).reshape(n, piece_len)


def yield_estimate(gpt2_counts: np.ndarray, ratio: float, prefilter: int,
                   piece_len: int = PIECE_LEN) -> Dict[str, int]:
    """What the long mode would get from documents of these GPT-2 lengths.

    FineWeb-edu's token_count column is GPT-2 tokens; ratio converts them to
    the training tokenizer's (measured by calibrate_ratio). An estimate: the
    ratio varies by document. Pieces are counted before the 1% held out.
    """
    counts = np.asarray(gpt2_counts, dtype=np.float64)
    kept = counts[counts >= prefilter]
    pieces = np.floor(np.floor(kept * ratio) / piece_len)
    return {"documents": int(counts.size), "prefiltered": int(kept.size),
            "qualifying": int((pieces > 0).sum()), "pieces": int(pieces.sum()),
            "tokens": int(pieces.sum()) * piece_len}


def calibrate_ratio(gpt2_counts: Sequence[int], counts: Sequence[int],
                    piece_len: int = PIECE_LEN, quantile: float = 0.999) -> Dict[str, Any]:
    """The training-tokenizer / GPT-2 token ratio over a sample of documents,
    and a loose pre-filter: the GPT-2 length below which a document cannot
    reach one piece unless its ratio is above the quantile-th of the sample.
    Rounded down to a multiple of 100."""
    gpt2 = np.asarray(gpt2_counts, dtype=np.float64)
    ours = np.asarray(counts, dtype=np.float64)
    per_document = ours / gpt2
    high = float(np.quantile(per_document, quantile))
    return {"documents": int(gpt2.size), "ratio": float(ours.sum() / gpt2.sum()),
            "ratio_quantile": quantile, "ratio_at_quantile": high,
            "prefilter": int(piece_len / high) // 100 * 100}


def prepare_long(batches: Iterable[Tuple[List[str], List[int]]],
                 encode: Callable[[List[str]], List[List[int]]],
                 prefilter: int, train_tokens: int, out: Path,
                 provenance: Dict[str, Any], piece_len: int = PIECE_LEN) -> Dict[str, Any]:
    """Write out/train.bin, out/heldout.bin and out/provenance.json.

    batches yields (texts, gpt2_counts) per parquet batch; encode tokenizes a
    list of texts without special tokens. Stops once train.bin holds at least
    train_tokens. provenance carries the source description and is completed
    with the counts. Returns it.
    """
    out.mkdir(parents=True, exist_ok=True)
    heldout: List[Tuple[bytes, np.ndarray]] = []
    docs = {"read": 0, "prefiltered": 0, "qualifying": 0, "train": 0, "heldout": 0}
    written = 0
    with open(out / TRAIN, "wb") as train:
        for texts, gpt2_counts in batches:
            docs["read"] += len(texts)
            chosen = [t for t, n in zip(texts, gpt2_counts) if n >= prefilter]
            docs["prefiltered"] += len(chosen)
            for text, ids in zip(chosen, encode(chosen) if chosen else []):
                pieces = cut_pieces(ids, piece_len)
                if not len(pieces):
                    continue
                docs["qualifying"] += 1
                digest = text_digest(text)
                if is_heldout(digest):
                    heldout.append((digest, pieces))
                    docs["heldout"] += 1
                    continue
                pieces.tofile(train)
                written += pieces.size
                docs["train"] += 1
                if written >= train_tokens:
                    break
            if written >= train_tokens:
                break
    held = 0
    with open(out / HELDOUT, "wb") as handle:
        for _, pieces in sorted(heldout, key=lambda item: item[0]):
            pieces.tofile(handle)
            held += pieces.size
    record = {**provenance, "piece_len": piece_len, "prefilter_gpt2_tokens": prefilter,
              "split": SPLIT_RULE, "documents": docs,
              "tokens": {"train": written, "heldout": held},
              "dtype": np.dtype(TOKEN_DTYPE).name,
              "bytes": {TRAIN: (out / TRAIN).stat().st_size,
                        HELDOUT: (out / HELDOUT).stat().st_size}}
    (out / PROVENANCE).write_text(json.dumps(record, indent=2) + "\n")
    return record
```

**Modify `scripts/prepare_data.py`:**

```diff
--- a/scripts/prepare_data.py
+++ b/scripts/prepare_data.py
@@ -1,19 +1,34 @@
 #!/usr/bin/env python
-"""Tokenize a corpus into the flat uint16 .bin that deluge.data reads.
-
-Streams by default: the dataset is never materialised on disk, only the token
-file is. That matters on Kaggle, where the working directory is the budget, and
-on a laptop with 27 GB free.
-
-    python scripts/prepare_data.py \\
-        --dataset HuggingFaceFW/fineweb-edu --name sample-10BT \\
-        --tokenizer mistralai/Mistral-7B-v0.1 \\
-        --tokens 600_000_000 --out data/tokens.bin
+"""Tokenize a corpus into the uint16 .bin files deluge.data reads.
+
+  measure  Read FineWeb-edu's token_count column (GPT-2 tokens) across every
+           shard -- parquet column projection, tens of MB, not the text --
+           calibrate the GPT-2 -> training-tokenizer ratio on a sample of
+           documents, and report the yield of whole 4,097-token pieces and a
+           loose pre-filter. Run it before fixing any dataset size (M1 design
+           6.1 step 1).
+  long     The M1 dataset: documents of at least 4,097 tokens, cut into whole
+           pieces, split 99/1 by a hash of their text, written as train.bin,
+           heldout.bin and provenance.json (deluge/data/prep.py says why).
+  stream   Documents concatenated into one stream with an EOS separator, for
+           short-context work. The original mode of this script.
+
+    python scripts/prepare_data.py measure \\
+        --dataset HuggingFaceFW/fineweb-edu --files 'sample/10BT/*.parquet' \\
+        --tokenizer mistralai/Mistral-7B-v0.1
+
+    python scripts/prepare_data.py long \\
+        --dataset HuggingFaceFW/fineweb-edu --files 'sample/10BT/*.parquet' \\
+        --revision <sha that measure printed> --tokenizer mistralai/Mistral-7B-v0.1 \\
+        --prefilter <from measure> --train-tokens 2_400_000_000 --out data/long4k
 
 Spec 7 reuses an existing 32k BPE tokenizer rather than training one. Whichever
-you pick, record it: the .json written alongside the .bin is what makes a run
-reproducible six months later, and retokenizing invalidates every checkpoint
-trained on the old ids.
+you pick, record it: provenance is what makes a run reproducible six months
+later, and retokenizing invalidates every checkpoint trained on the old ids.
+
+measure and long read parquet directly and tokenize with the tokenizers
+library: `pip install huggingface_hub pyarrow tokenizers`. stream needs
+`pip install datasets transformers`.
 """
 
 import argparse
@@ -28,26 +43,95 @@ import numpy as np
 sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
 
 from deluge.data import TOKEN_DTYPE  # noqa: E402
+from deluge.data.prep import calibrate_ratio, prepare_long, yield_estimate  # noqa: E402
 
 MAX_TOKEN_ID = np.iinfo(TOKEN_DTYPE).max
 
 
-def main(argv=None) -> int:
-    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
-    parser.add_argument("--dataset", required=True, help="HuggingFace dataset id")
-    parser.add_argument("--name", default=None, help="dataset config name")
-    parser.add_argument("--split", default="train")
-    parser.add_argument("--text-field", default="text")
-    parser.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer id")
-    parser.add_argument("--tokens", type=int, required=True,
-                        help="stop after this many tokens")
-    parser.add_argument("--out", required=True, help="output .bin path")
-    parser.add_argument("--batch", type=int, default=1000,
-                        help="documents per tokenizer call")
-    parser.add_argument("--no-streaming", action="store_true",
-                        help="download the dataset instead of streaming it")
-    args = parser.parse_args(argv)
+# ---- parquet and the tokenizer (measure, long) ------------------------------- #
+
+def source(dataset: str, files: str, revision):
+    """(filesystem, the revision pinned, the matching parquet paths)."""
+    from huggingface_hub import HfApi, HfFileSystem
+
+    revision = revision or HfApi().dataset_info(dataset).sha
+    fs = HfFileSystem()
+    paths = sorted(fs.glob(f"datasets/{dataset}@{revision}/{files}"))
+    if not paths:
+        raise SystemExit(f"no files match {files!r} in {dataset}@{revision}")
+    return fs, revision, paths
+
+
+def parquet_batches(fs, paths, columns, batch_size=1000):
+    """(path, pyarrow RecordBatch) over every row of paths, reading only columns."""
+    import pyarrow.parquet as pq
+
+    for path in paths:
+        with fs.open(path, "rb") as handle:
+            for batch in pq.ParquetFile(handle).iter_batches(batch_size=batch_size,
+                                                              columns=columns):
+                yield path, batch
+
+
+def tokenizer(name: str):
+    """(vocab size, encode: list of texts -> list of id lists, no special tokens)."""
+    from tokenizers import Tokenizer
+
+    tok = Tokenizer.from_pretrained(name)
+    vocab = tok.get_vocab_size()
+    if vocab > MAX_TOKEN_ID + 1:
+        raise SystemExit(f"tokenizer vocab {vocab} exceeds uint16; widen TOKEN_DTYPE "
+                         f"in deluge/data/stream.py")
+    return vocab, lambda texts: [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
+
+
+def measure(args) -> int:
+    fs, revision, paths = source(args.dataset, args.files, args.revision)
+    counts = np.concatenate([batch.column("token_count").to_numpy()
+                             for _, batch in parquet_batches(fs, paths, ["token_count"], 100_000)])
+    _, encode = tokenizer(args.tokenizer)
+    texts, gpt2 = [], []
+    for _, batch in parquet_batches(fs, paths[:1], ["text", "token_count"]):
+        for text, n in zip(batch.column("text").to_pylist(),
+                           batch.column("token_count").to_pylist()):
+            if n >= args.calibrate_min:
+                texts.append(text)
+                gpt2.append(n)
+        if len(texts) >= args.calibrate:
+            break
+    calibration = calibrate_ratio(gpt2, [len(ids) for ids in encode(texts)])
+    print(json.dumps({
+        "dataset": args.dataset, "revision": revision, "files": args.files,
+        "shards": len(paths), "documents": int(counts.size),
+        "gpt2_tokens": int(counts.sum()), "calibration": calibration,
+        "yield": yield_estimate(counts, calibration["ratio"], calibration["prefilter"]),
+    }, indent=2))
+    return 0
+
+
+def long(args) -> int:
+    fs, revision, paths = source(args.dataset, args.files, args.revision)
+    vocab, encode = tokenizer(args.tokenizer)
+    read, started = [], time.time()
+
+    def batches():
+        for index, (path, batch) in enumerate(parquet_batches(fs, paths, ["text", "token_count"])):
+            if not read or read[-1] != path:
+                read.append(path)
+                print(f"[prep] {path} ({time.time() - started:.0f} s)", flush=True)
+            yield batch.column("text").to_pylist(), batch.column("token_count").to_pylist()
 
+    record = prepare_long(
+        batches(), encode, args.prefilter, args.train_tokens, Path(args.out),
+        {"dataset": args.dataset, "revision": revision, "files": args.files,
+         "files_read": read, "tokenizer": args.tokenizer, "vocab_size": vocab})
+    print(json.dumps(record, indent=2))
+    return 0
+
+
+# ---- stream (the original mode) ------------------------------------------------ #
+
+def stream(args) -> int:
     try:
         from datasets import load_dataset
         from transformers import AutoTokenizer
@@ -55,14 +139,14 @@ def main(argv=None) -> int:
         print("needs `pip install datasets transformers`", file=sys.stderr)
         return 1
 
-    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
-    if tokenizer.vocab_size > MAX_TOKEN_ID:
-        print(f"tokenizer vocab {tokenizer.vocab_size} exceeds uint16; widen "
-              f"TOKEN_DTYPE in deluge/data.py", file=sys.stderr)
+    tok = AutoTokenizer.from_pretrained(args.tokenizer)
+    if tok.vocab_size > MAX_TOKEN_ID:
+        print(f"tokenizer vocab {tok.vocab_size} exceeds uint16; widen "
+              f"TOKEN_DTYPE in deluge/data/stream.py", file=sys.stderr)
         return 1
     # Documents are concatenated into one stream, so they need a boundary token
     # or the model learns to run one document into the next.
-    separator = tokenizer.eos_token_id
+    separator = tok.eos_token_id
     if separator is None:
         print("tokenizer has no eos_token_id to separate documents", file=sys.stderr)
         return 1
@@ -79,7 +163,7 @@ def main(argv=None) -> int:
         batch: list[str] = []
 
         def flush(batch: list[str]) -> int:
-            encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]
+            encoded = tok(batch, add_special_tokens=False)["input_ids"]
             flat = [t for ids in encoded for t in (*ids, separator)]
             remaining = args.tokens - written
             chunk = np.asarray(flat[:remaining], dtype=TOKEN_DTYPE)
@@ -103,7 +187,7 @@ def main(argv=None) -> int:
     print()
     meta = {
         "dataset": args.dataset, "name": args.name, "split": args.split,
-        "tokenizer": args.tokenizer, "vocab_size": tokenizer.vocab_size,
+        "tokenizer": args.tokenizer, "vocab_size": tok.vocab_size,
         "eos_token_id": separator, "tokens": written,
         "dtype": np.dtype(TOKEN_DTYPE).name,
         "bytes": out.stat().st_size,
@@ -114,5 +198,48 @@ def main(argv=None) -> int:
     return 0
 
 
+def main(argv=None) -> int:
+    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
+    modes = parser.add_subparsers(dest="mode", required=True)
+
+    for name in ("measure", "long"):
+        mode = modes.add_parser(name)
+        mode.add_argument("--dataset", required=True, help="HuggingFace dataset id")
+        mode.add_argument("--files", required=True,
+                          help="parquet glob inside the dataset repo, e.g. 'sample/10BT/*.parquet'")
+        mode.add_argument("--revision", default=None,
+                          help="dataset commit; default: the current one, which is printed")
+        mode.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer id")
+    measure_mode, long_mode = modes.choices["measure"], modes.choices["long"]
+    measure_mode.add_argument("--calibrate", type=int, default=3000,
+                              help="documents to tokenize for the ratio")
+    measure_mode.add_argument("--calibrate-min", type=int, default=2000,
+                              help="GPT-2 length a calibration document needs: "
+                                   "the ratio that matters is long documents'")
+    long_mode.add_argument("--prefilter", type=int, required=True,
+                           help="GPT-2 token_count below which a document is skipped "
+                                "untokenized (measure suggests one)")
+    long_mode.add_argument("--train-tokens", type=int, required=True,
+                           help="stop once train.bin holds this many")
+    long_mode.add_argument("--out", required=True, help="output directory")
+
+    stream_mode = modes.add_parser("stream")
+    stream_mode.add_argument("--dataset", required=True, help="HuggingFace dataset id")
+    stream_mode.add_argument("--name", default=None, help="dataset config name")
+    stream_mode.add_argument("--split", default="train")
+    stream_mode.add_argument("--text-field", default="text")
+    stream_mode.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer id")
+    stream_mode.add_argument("--tokens", type=int, required=True,
+                             help="stop after this many tokens")
+    stream_mode.add_argument("--out", required=True, help="output .bin path")
+    stream_mode.add_argument("--batch", type=int, default=1000,
+                             help="documents per tokenizer call")
+    stream_mode.add_argument("--no-streaming", action="store_true",
+                             help="download the dataset instead of streaming it")
+
+    args = parser.parse_args(argv)
+    return {"measure": measure, "long": long, "stream": stream}[args.mode](args)
+
+
 if __name__ == "__main__":
     sys.exit(main())
```

**Create `scripts/kaggle_prep.py`:**

```python
#!/usr/bin/env python
"""Render the Kaggle CPU kernel that builds the M1 dataset (M1 design 6.1 step 6).

The kernel, deluge-prep-long4k, is private, CPU-only and has internet. It
clones this repo at a pinned commit and runs `scripts/prepare_data.py long`
into /kaggle/working, so the hours of download and tokenizing run on Kaggle
rather than on the home PC. Its output becomes the private dataset every M1 arm
attaches (docs/kaggle.md, "Data").

    python scripts/kaggle_prep.py --owner heylaine --commit <sha on GitHub> \\
        --dir /tmp/prep-kernel -- \\
        --dataset HuggingFaceFW/fineweb-edu --files 'sample/10BT/*.parquet' \\
        --revision <sha> --tokenizer mistralai/Mistral-7B-v0.1 \\
        --prefilter <n> --train-tokens 2_400_000_000
    KAGGLE_CONFIG_DIR=~/Downloads kaggle kernels push -p /tmp/prep-kernel

Everything after `--` is passed to `prepare_data.py long`; --out is the
kernel's.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = "https://github.com/heylain/Deluge"
SLUG = "deluge-prep-long4k"

KERNEL = '''"""Builds the Deluge M1 dataset. Rendered by scripts/kaggle_prep.py."""
import json
import subprocess
import sys

PARAMS = json.loads({params!r})
SRC = "/tmp/deluge-src"
subprocess.run(["git", "clone", "--quiet", PARAMS["repo"], SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "--quiet", PARAMS["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", SRC,
                "huggingface_hub", "pyarrow", "tokenizers"], check=True)
subprocess.run([sys.executable, SRC + "/scripts/prepare_data.py", "long",
                *PARAMS["args"], "--out", "/kaggle/working"], check=True)
'''


def render(dest: Path, owner: str, commit: str, prep_args: list) -> None:
    if "--out" in prep_args:
        raise ValueError("--out is the kernel's: /kaggle/working, whose files become the dataset")
    dest.mkdir(parents=True, exist_ok=True)
    params = json.dumps({"repo": REPO, "commit": commit, "args": prep_args})
    (dest / "prep_kernel.py").write_text(KERNEL.format(params=params))
    (dest / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{SLUG}", "title": SLUG, "code_file": "prep_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": False, "enable_internet": True, "machine_shape": "",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }, indent=2) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--owner", required=True, help="Kaggle username")
    parser.add_argument("--commit", required=True,
                        help="a commit the kernel can clone from GitHub")
    parser.add_argument("--dir", required=True, type=Path, help="where to render the kernel")
    parser.add_argument("prep_args", nargs=argparse.REMAINDER,
                        help="-- then the arguments for prepare_data.py long")
    args = parser.parse_args(argv)
    prep_args = args.prep_args[1:] if args.prep_args[:1] == ["--"] else args.prep_args
    render(args.dir, args.owner, args.commit, prep_args)
    print(f"rendered {args.dir}; push it with: kaggle kernels push -p {args.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_prep.py tests/test_prep_scripts.py -q`
Expected: `16 passed`. Then `$PY -m pytest -q`: `449 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/data/prep.py scripts/prepare_data.py scripts/kaggle_prep.py tests/test_prep.py tests/test_prep_scripts.py
git commit -F - <<'EOF'
data: long-document prep in 4,097-token pieces, split by a text hash

prepare_data.py gains measure (yield from the token_count column, a
calibrated GPT-2 ratio and pre-filter) and long (whole pieces, a 99/1
blake2b split, heldout.bin in digest order, provenance); the old mode is
the stream subcommand. kaggle_prep.py renders the CPU kernel that builds
the dataset on Kaggle.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

