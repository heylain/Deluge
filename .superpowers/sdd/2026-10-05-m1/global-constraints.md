## Global Constraints

- **Branch and checkout.** All work is on `m1` in the main checkout, `/home/LAIN/dev/Deluge`, not a worktree. `.venv`'s editable install points at the main checkout, so tests in a worktree would import the wrong files.
- **Outward-facing actions need the user's yes in this session.** That covers git push, merge, creating or pushing Kaggle kernels or datasets, anything on Hugging Face, and GitHub secrets. Read-only Kaggle and Hugging Face calls are fine. The local credentials are `KAGGLE_CONFIG_DIR=~/Downloads`.
- **The local GPU is for Task 17's short runs only.** The house shares one power bill.
- **Torch boundary.** torch is imported only by `deluge/model/`, `deluge/kernels/`, `deluge/train/trainer.py` (lazily, inside functions) and `deluge/train/smoke.py`. `deluge/config.py`, `deluge/train/{config,loop,monitors,checkpoint}.py`, `deluge/data/`, `deluge/chain/` and `deluge/eval/` stay importable without torch.
- **No Triton and no kernel registry in M1** (design D2). The mixers import `head_chunked_scan` directly.
- **No hyperparameter in Python.** Shapes and budgets live in YAML. The spec's pre-registered constants are named constants, and nothing configures them: `SCAN_CHUNK = 64`, `GATE_BIAS = 1.278`, `STD = 0.02`, `PIECE_LEN = 4097`, `SUBSET_PIECES = 488`, `BUCKETS = ((0, 512), (512, 1536), (1536, 4096))`, noise floor `0.01`, late-divergence tolerance `0.02`, decay bounds `0.5` / `0.9999`, skip bound `1%`, export grace `3 h`.
- **Shapes.** `seq_len` is 4096, and `global_batch_tokens` is 262,144 (64 sequences). Training is fp16 on the T4. The scan runs in fp32 with autocast off. Seeds are 1234, 4321 and 7777.
- **Parameter counts** (design §4.5), exact: A0 110,017,644; conv 110,091,336; LRU 109,945,068; transformer 110,070,528.
- **The dataset** is `heylaine/deluge-long4k`, and runs reference it as `data: heylaine/deluge-long4k:train.bin`. Run names are as in design §8.2.
- **Commits.** Messages read `<area>: <summary>`, with the areas `git log` uses: kernels, config, train, data, model, chain, eval, scripts, docs. Every message ends with these two lines:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
  ```
- **Style.** Module docstrings say *why*. Comments go on non-obvious lines. Error messages name the fix. Match the surrounding code.

