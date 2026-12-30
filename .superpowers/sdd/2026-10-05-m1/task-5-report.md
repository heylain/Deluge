# Task 5 Report: Piece-mode data reading

## Implementation Summary

Implemented piece-mode data reading in `deluge/data/stream.py` and exported new interfaces from `deluge/data/__init__.py`. The implementation enables TokenStream to read long documents in fixed 4,097-token pieces (seq_len + 1), ensuring that every target sequence stays within its document boundary.

### What was implemented

1. **`load_provenance(data_path)` function** in `deluge/data/stream.py`:
   - Reads `provenance.json` file adjacent to a token file
   - Returns `Optional[Dict[str, Any]]` with metadata like `piece_len`
   - Returns `None` if provenance file does not exist

2. **`PROVENANCE` constant** in `deluge/data/stream.py`:
   - Exported as `PROVENANCE = "provenance.json"`

3. **Enhanced `TokenStream.__init__()` method**:
   - Added optional `piece_len` parameter (default `None`)
   - When `piece_len` is provided:
     - Validates that `piece_len == seq_len + 1` (raises `ValueError` if mismatch)
     - Sets `stride = piece_len` (instead of `seq_len`)
     - Computes `n_sequences = len(tokens) // piece_len` (never reads partial pieces)
   - When `piece_len` is `None` (contiguous mode):
     - Sets `stride = seq_len`
     - Computes `n_sequences = (len(tokens) - 1) // seq_len` (original behavior)

4. **New `stride` attribute** on `TokenStream`:
   - Stores either `seq_len` (contiguous) or `piece_len` (piece mode)
   - Used in `start_of()` to compute sequence offsets: `offset * self.stride`

5. **Enhanced `TokenStream.from_path()` classmethod**:
   - Reads `provenance.json` adjacent to the token file (if it exists)
   - Extracts `piece_len` from provenance metadata
   - Passes `piece_len` to constructor

6. **`piece_batches()` function** in `deluge/data/stream.py`:
   - Generator yielding `(inputs, targets)` tuples in file order
   - Parameters:
     - `tokens`: numpy array of tokens
     - `piece_len`: length of each piece (seq_len + 1)
     - `n_pieces`: number of pieces to read (None = all whole pieces)
     - `batch`: how many pieces per batch
   - Returns batches with shape `[batch_size, piece_len]`
   - Converts to int64 dtype
   - Used by held-out evaluator (Task 10)

7. **Updated `deluge/data/__init__.py`** exports:
   - Added: `PROVENANCE`, `load_provenance`, `piece_batches`

## TDD Evidence

### RED: Failing tests (before implementation)

**Command:**
```bash
.venv/bin/python -m pytest tests/test_data.py -q
```

**Output:**
```
==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_data.py ______________________
ImportError while importing test module '/home/LAIN/dev/Deluge/tests/test_data.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/usr/lib/python3.14/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level=0), context=sys.modules, fromlist=('',), level=0)
tests/test_data.py:10: in <module>
    from deluge.data import TokenStream, permute, piece_batches
E   ImportError: cannot import name 'piece_batches' from 'deluge.data' (/home/LAIN/dev/Deluge/deluge/data/__init__.py)
=========================== short test summary info ============================
1 error in 0.10s
```

**Why expected:** The test file imports `piece_batches` from `deluge.data`, which did not exist before implementation.

### GREEN: Passing tests (after implementation)

**Command:**
```bash
.venv/bin/python -m pytest tests/test_data.py -q
```

**Output:**
```
...............................                                          [100%]
31 passed in 0.12s
```

All 31 test cases in `test_data.py` pass, including:
- `test_piece_mode_keeps_every_target_inside_its_piece()` - verifies piece boundaries
- `test_piece_mode_reads_every_piece_once_per_epoch()` - verifies piece enumeration
- `test_a_partial_final_piece_is_never_read()` - verifies truncation handling
- `test_rejects_pieces_that_do_not_fit_the_sequence_length()` - verifies validation
- `test_from_path_reads_the_piece_length_from_provenance()` - verifies provenance loading
- `test_without_provenance_the_stream_is_contiguous_as_before()` - verifies backward compatibility
- `test_piece_batches_reads_pieces_in_file_order()` - verifies batch generation
- `test_piece_batches_stops_at_the_last_whole_piece()` - verifies boundary handling

### Full suite

**Command:**
```bash
.venv/bin/python -m pytest -q
```

**Output:**
```
........................................................................ [ 20%]
........................................................................ [ 40%]
........................................................................ [ 61%]
....................................................................s... [ 81%]
.................................................................        [100%]
352 passed, 1 skipped in 1.46s
```

Count matches the brief's expected `352 passed, 1 skipped`.

## Files Changed

- `deluge/data/stream.py` (70 lines added, 6 lines modified)
- `deluge/data/__init__.py` (6 lines modified)
- `tests/test_data.py` (67 lines added)

**Total: 3 files changed, 132 insertions(+), 11 deletions(-)**

## Commit

**SHA:** `2c531d7` (short form: `2c531d7ecfd0638a6ecff1473c33faf57c986437`)

**Subject:** `data: piece mode, so every target stays inside its document`

**Message:**
```
A provenance.json naming piece_len makes the stream step by the piece
(seq_len + 1), and a mismatch refuses to start. piece_batches reads the
held-out set in file order.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

## Self-Review Findings

1. **Implementation matches brief exactly:**
   - All required functions and constants exported
   - Docstrings added explaining purpose and behavior
   - Error messages are clear and actionable
   - Code style matches surrounding modules

2. **Test coverage comprehensive:**
   - Piece boundary verification
   - Epoch and permutation handling
   - Partial piece truncation
   - Validation of piece_len constraint
   - Provenance loading from file
   - Backward compatibility (no provenance)
   - Batch generation and dtype conversion
   - Edge cases (n_pieces=None, partial final pieces)

3. **No issues or concerns:**
   - Block application succeeded cleanly
   - All tests pass (31 in test_data.py, 352 total)
   - No warnings or errors in output
   - Git status clean after commit
   - Commit message includes required attribution

4. **Design alignment:**
   - Torch boundary respected: no torch imports in stream.py
   - No new hyperparameters introduced (piece_len comes from provenance)
   - Piece mode is opt-in via provenance.json (contiguous mode remains default)
   - piece_batches function serves held-out evaluator as designed

## Fix Round 1: Strengthen provenance test

**Review finding:** The test `test_from_path_reads_the_piece_length_from_provenance` was too weak. It only asserted `n_sequences == 10`, which holds both in piece mode (10 pieces of 65 tokens each) and contiguous mode (650 tokens at seq_len=64 gives (650-1)//64 = 10 sequences). The test did not actually verify that the provenance hand-off was working.

**Fix applied:** Modified the test to assert `piece_len == PIECE and stride == PIECE` in addition to `n_sequences == 10`. This ensures the test specifically validates that `TokenStream.from_path()` correctly reads and applies the `piece_len` from provenance.json.

**What changed:**
```diff
def test_from_path_reads_the_piece_length_from_provenance(tmp_path):
    path = tmp_path / "train.bin"
    pieces().tofile(path)
    (tmp_path / "provenance.json").write_text('{"piece_len": 65}')
-   assert TokenStream.from_path(path, seq_len=64, seed=3).n_sequences == 10
+   s = TokenStream.from_path(path, seq_len=64, seed=3)
+   assert s.piece_len == PIECE and s.stride == PIECE and s.n_sequences == 10
```

**Mutation check (proves the fix detects missing provenance handling):**

**Command:**
```bash
.venv/bin/python -m pytest tests/test_data.py -q -k from_path_reads_the_piece_length
```

With `from_path()` modified to pass `piece_len=None` instead of `provenance.get("piece_len")`:

**Output:**
```
FAILED tests/test_data.py::test_from_path_reads_the_piece_length_from_provenance - assert (None == 65)
 +  where None = <deluge.data.stream.TokenStream object at 0x7fc94cb2a270>.piece_len
```

After restoring the original `from_path()` code:

**Command:**
```bash
.venv/bin/python -m pytest tests/test_data.py -q -k from_path_reads_the_piece_length
```

**Output:**
```
.                                                                        [100%]
1 passed in 0.04s
```

**Full test suite after fix:**

**Command:**
```bash
.venv/bin/python -m pytest tests/test_data.py -q
```

**Output:**
```
...............................                                          [100%]
31 passed in 0.12s
```

**Command:**
```bash
.venv/bin/python -m pytest -q
```

**Output:**
```
........................................................................ [ 20%]
........................................................................ [ 40%]
........................................................................ [ 61%]
....................................................................s... [ 81%]
.................................................................        [100%]
352 passed, 1 skipped in 1.44s
```

**Fix commit:**

**SHA:** `68c6b91`

**Subject:** `data: the provenance test checks the piece length it hands over`

**Message:**
```
The old assertion (n_sequences == 10) held both in piece mode (10 pieces
of 65 tokens) and contiguous mode (650 tokens at seq_len=64), so it did not
verify the provenance hand-off. Now the test asserts piece_len and stride too.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
```

**File changed:** `tests/test_data.py` (2 insertions, 1 deletion)
