#!/usr/bin/env bash
# M1 plan Task 17, Steps 1-5, unattended and offline: the GPU check, the
# suite on the GPU, the micro-batch probes, then every arm run to completion
# at the chosen size. Steps 6-8 (contingencies, base.yaml, docs, commit) are
# left for the controller to do from what this writes to runs/task17/.
#
# Launch (fish or bash):
#   systemd-run --user --unit=deluge-task17 --collect bash ~/dev/Deluge/.superpowers/sdd/2026-10-05-m1/task17-smoke.sh
# Follow:   tail -f ~/dev/Deluge/runs/task17/console.txt
# Stop:     systemctl --user stop deluge-task17
set -u
cd "${DELUGE_ROOT:-/home/LAIN/dev/Deluge}" || exit 1

# hypridle suspends after 15 idle minutes, which would kill the run. An idle
# + sleep block inhibitor stops hypridle's timeouts and refuses the suspend.
if [ -z "${DELUGE_INHIBITED:-}" ]; then
  export DELUGE_INHIBITED=1
  exec systemd-inhibit --what=idle:sleep --mode=block \
      --who="Deluge Task 17" --why="M1 GPU smoke (~2 h)" bash "$0" "$@"
fi

LOG=runs/task17
mkdir -p "$LOG"
exec > >(tee -a "$LOG/console.txt") 2>&1
PY=${DELUGE_PY:-.venv-cuda/bin/python}   # overridable for a dry run
SUMMARY="$LOG/summary.txt"
say() { echo "[task17 $(date +%H:%M:%S)] $*"; }
note() { echo "$*" | tee -a "$SUMMARY"; }
: > "$SUMMARY"

say "start $(date -Is), commit $(git rev-parse --short HEAD), dirty: $(git status --porcelain | wc -l) files"
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader

# --- Step 1: the wheel runs on sm_120 -------------------------------------
say "step 1: GPU check"
if ! "$PY" -c "
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
v = (x @ x).float().abs().mean().item()
assert torch.cuda.get_device_capability(0) == (12, 0) and v == v and v != float('inf'), v
print(v)"; then
  note "STEP1 FAIL: the CUDA wheel does not run here; nothing else ran"
  exit 1
fi
note "STEP1 ok"

# --- Step 3: the smoke data (downloaded beforehand; no internet now) ------
if [ "$(stat -Lc %s data/smoke/heldout.bin 2>/dev/null)" != 50638920 ] \
    || ! grep -q '"piece_len": 4097' data/smoke/provenance.json; then
  note "STEP3 FAIL: data/smoke/heldout.bin or provenance.json missing or wrong"
  exit 1
fi
note "STEP3 ok (data/smoke present)"

# --- Step 2: the suite on the GPU (a failure is reported, not fatal) ------
say "step 2: pytest on the GPU"
"$PY" -m pytest -q -p no:cacheprovider > "$LOG/pytest.txt" 2>&1
note "STEP2 exit $? : $(tail -1 "$LOG/pytest.txt")"

ARMS="A0_scan_only A1_conv_baseline A1_lru_baseline A0_transformer_baseline"

# --- Step 4: probe per-GPU micro-batch 1, 2, 4, 8 for 90 s each ------------
say "step 4: probes"
mkdir -p runs
for arm in $ARMS; do
  for mb in 1 2 4 8; do
    out=runs/probe-$arm-$mb; rm -rf "$out"
    say "probe $arm mb=$mb"
    "$PY" -m deluge.train --model configs/ablations/$arm.yaml \
        --train configs/train/rehearse.yaml --data data/smoke/heldout.bin --out "$out" \
        --device cuda --micro-batch $mb --deadline-minutes 1.5 > "$out.txt" 2>&1
    code=$?
    "$PY" - "$arm" "$mb" "$code" "$out" >> "$LOG/probes.tsv" <<'EOF'
import json, pathlib, sys
arm, mb, code, out = sys.argv[1:]
steps = []
log = pathlib.Path(out, "log.jsonl")
if log.exists():
    steps = [r for r in map(json.loads, log.read_text().splitlines()) if r.get("event") == "step"]
text = pathlib.Path(out + ".txt").read_text(errors="replace")
oom = "out of memory" in text.lower()
last = steps[-1] if steps else {}
print("\t".join(map(str, [arm, mb, code, "oom" if oom else "-", len(steps),
                          last.get("peak_reserved_gib"), last.get("tokens_per_second")])))
EOF
    tail -1 "$LOG/probes.tsv"
    rm -rf "$out"
    grep -qi "out of memory" "$out.txt" && break
  done
done

# Pick: per arm the largest mb that exited 2 (the deadline) with peak <= 13.0
# GiB; the per-GPU size is the smallest of those. An arm with none blocks.
MB=$("$PY" - "$LOG/probes.tsv" <<'EOF'
import sys
best, bad = {}, []
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
arms = list(dict.fromkeys(r[0] for r in rows))
for arm, mb, code, oom, n, peak, tps in rows:
    if code == "2" and peak not in ("None", "") and float(peak) <= 13.0:
        best[arm] = max(best.get(arm, 0), int(mb))
for arm in arms:
    if arm not in best:
        bad.append(arm)
print(min(best.values()) if best and not bad else "0", " ".join(bad))
EOF
)
BLOCKED=${MB#* }; MB=${MB%% *}
if [ "$MB" = 0 ]; then
  note "STEP4 BLOCKED: no fitting size for: $BLOCKED (OOM at mb=1 -> contingency (b); other crash -> read runs/probe-<arm>-<mb>.txt, maybe contingency (a))"
  exit 1
fi
note "STEP4 ok: per-GPU micro-batch $MB (micro_batch $((MB * 2)) in base.yaml)"

# --- Step 5: every arm to completion at that size --------------------------
say "step 5: full smokes at mb=$MB"
for arm in $ARMS; do
  out=runs/smoke-$arm; rm -rf "$out"
  say "smoke $arm"
  "$PY" -m deluge.train --model configs/ablations/$arm.yaml \
      --train configs/train/rehearse.yaml --data data/smoke/heldout.bin --out "$out" \
      --device cuda --micro-batch "$MB" --deadline-minutes 0 2>&1 | tee "$out.txt"
  code=${PIPESTATUS[0]}
  rm -f "$out"/step-*.pt
  "$PY" - "$arm" "$code" "$out" <<'EOF' | tee -a "$SUMMARY"
import json, math, pathlib, sys
arm, code, out = sys.argv[1:]
log = pathlib.Path(out, "log.jsonl")
rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
steps = [r for r in rows if r.get("event") == "step"]
evals = [r["step"] for r in rows if r.get("event") == "eval"]
finals = [r for r in rows if r.get("event") == "final_eval"]
fe = pathlib.Path(out, "final_eval.json")
full = json.loads(fe.read_text()).get("full_loss") if fe.exists() else None
skips_at = [s["step"] for p, s in zip([{"skipped_steps": 0}] + steps, steps)
            if s.get("skipped_steps", 0) > p.get("skipped_steps", 0)]
nan = [s["step"] for s in steps if not math.isfinite(s["loss"])]
tps = [s["tokens_per_second"] for s in steps[5:] if s.get("tokens_per_second")]
sdpa = pathlib.Path(out + ".txt").read_text(errors="replace").count("SDPA pinned to the memory-efficient backend")
ok = (code == "0" and full is not None and math.isfinite(full) and evals[:2] == [40, 80]
      and len(finals) == 1 and sdpa == 1 and not nan)
print(f"STEP5 {arm}: {'ok' if ok else 'CHECK'} exit {code}; final full_loss {full}; "
      f"evals at {evals}; final_eval records {len(finals)}; SDPA line x{sdpa}; "
      f"peak_reserved_gib {steps[-1].get('peak_reserved_gib') if steps else None}; "
      f"tokens/s median {sorted(tps)[len(tps)//2] if tps else None}; "
      f"last step loss {steps[-1]['loss'] if steps else None}; "
      f"skipped {steps[-1].get('skipped_steps') if steps else None} at steps {skips_at}; "
      f"non-finite losses at {nan}")
EOF
done
say "done $(date -Is)"
note "DONE $(date -Is)"
