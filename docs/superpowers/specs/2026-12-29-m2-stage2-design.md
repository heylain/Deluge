# M2 stage 2: v0.3 recurrent core — design

Date: 2026-12-29 · Status: approved 2026-12-29 · Plan: `docs/superpowers/plans/2026-12-29-m2-stage2.md`

This is the second of M2's four v0.3 stages (§2). Building on Stage 1's `A2: GLOBAL` verdict (`docs/results/m2.md`), it upgrades the recurrent `CfC` mixer on the `A2_global_layer` backbone (`G`), tests an upgraded `O(d_inner)` vector-state recurrence (`V`) and an L2-resident continuous-time associative matrix-state recurrence (`M`, `Δ`-DeltaRule) against reused `G` (`m2-a2-glob-s1..3`), and fixes before any run the rule that decides which recurrent core carries forward into Stage 3 and M3. Where this file says nothing, M1's and Stage 1's choices hold (`docs/superpowers/specs/2026-10-01-m1-design.md`, `docs/superpowers/specs/2026-12-17-m2-stage1-design.md`: data, seeds, budgets, eval, stability, platform parity, export).

Each decision below is marked as the **owner's** (made in the brainstorm on 2026-12-29) or as the **designer's call** (made in writing this, with the reason, open to the owner's correction).

## 1. Goal

M1 (`A1: GO`, `docs/results/m1.md`) proved that a gated recurrence beats an LFM2-style kernel-3 gated short convolution by `+0.1197` nats at `2.26B` tokens, while also exposing three structural limits of the v0.2 scalar-head positive-decay CfC (`docs/cfc-hybrid-spec.md` §3):

1. **Coupled decay and write (`b_t = sqrt(1 − a_t²)`):** Griffin normalisation couples memory horizon to write amplitude. A head holding a 1,000-token memory (`a_t = 0.999`) is forced to scale every incoming token by `b_t = 0.0447`; writing a salient fact strongly requires dropping `a_t` and erasing prior history. In M1's A0 diagnosis (`docs/results/m1.md`), long-memory heads carried smaller readout gates in every layer and transmitted only `0.006` nats from beyond the 512-token window.
2. **Positive real diagonal eigenvalues (`a_t ∈ (0, 1)`):** Monotone real exponential decay cannot represent oscillatory phase clocks, modular counting, or parity flips (`a_t < 0`), noted in spec §3 as an expressivity limitation.
3. **1D vector state capacity (`h_t ∈ ℝ^{d_inner}`):** A single vector per layer superposes all past writes without key-addressed retrieval or targeted erasure; once Stage 1 retired chunk summaries (`d_S = −0.000032` nats) in favour of selective global attention (`G`, block 8 of 12, `d_G = +0.048993` nats), the nine recurrent C-slot layers still perform all local and inter-window state propagation across the rest of the stack.

Stage 2 tests whether lifting limits (1)–(2) inside an `O(d_inner)` vector state (`V`, `cfc_v3`) already improves held-out language modelling over `G`, and whether adding an L2-resident continuous-time error-correcting associative matrix state (`M`, `cfc_delta`, `Δ`-DeltaRule with `d_state = 32`) earns its larger recurrent state footprint over `V` when all three arms are matched to `G`'s active weight bytes per token.

Why the bytes and L2 numbers matter. The spec judges every choice by bytes read from DRAM per generated token at batch 1 on a 16 GB RTX 5070 Ti (`48.0 MiB` L2 cache on `sm_120`). Matching `V` and `M` to `G`'s `110.02M` weight parameters keeps DRAM weight bytes per token constant across all three arms. `V`'s recurrent state remains tiny (`40.5 KiB` fp32 on Dev; `216 KiB` fp32 across Target v1's 18 CfC layers). `M`'s matrix state (`d_state = 32`) occupies `972 KiB` (`0.95 MiB`) fp32 across Dev's 9 CfC layers and `5.91 MiB` fp32 across Target v1's 18 CfC layers (`P = 168`, iso-param to v1)—small enough to stay L2-resident (`0` extra DRAM bytes/token) alongside Stage 4's `30–38 MiB` L2-pinned Recurrent CfC-MTP drafter (`docs/cfc-hybrid-spec.md` §7), while costing `~27×` larger state snapshots during `k = 3` speculative rollback (`~23.6 MiB` for 4 draft positions vs. `< 1 MiB` for `V`) and custom WY/DeltaRule Triton kernels in M3/M4.

Done means: `docs/results/m2.md` states the Stage 2 outcome under `## Stage 2: v0.3 recurrent core`, produced by `scripts/m2_verdict.py s2` (§9) from exported results, with the reported measures (§8) and caveats, and `docs/cfc-hybrid-spec.md` §3 matches what won.

## 2. M2 in stages

Following Stage 1's `GLOBAL` outcome and the v0.3 roadmap (`docs/cfc-hybrid-spec.md` §13), M2 runs in four sequential stages on the local RTX 5070 Ti:

| Stage | Status | Builds | Decides |
|---|---|---|---|
| 1 | Done 2026-12-29 (`A2: GLOBAL`) | chunk-summary attention, mask oracle, global-layer arm `G` | retires summaries; selects `A2_global_layer` (`G`) as Stage 2's baseline |
| 2 (this file) | Active | `cfc_v3` (decoupled `λ_t`/`β_t` + 2D damped oscillator) and `cfc_delta` (`+` `Δ`-DeltaRule matrix state, `d_state = 32`), chunkwise scans + reference twins | `BASELINE` (`G`) vs. `VECTOR` (`V`) vs. `MATRIX` (`M`) recurrent core |
| 3 | Next | YOCO-style cross-layer global KV sharing, `n_sink` sweep (`1/4/16`), optional static unit-dropout (`LayerSkip`) | Target v1 attention topology, `n_sink` (spec §16 M3), and static Tier 0 effort dial |
| 4 | Final M2 stage | L2-resident self-feeding `k = 3` Recurrent CfC-MTP drafter (own slim block vs. shared trunk block + frequency-ordered vocab shortlist) | MTP architecture & block sharing (spec §16 M3) on `k = 1, 2, 3` draft acceptance vs. trunk CE |

Stage 3's base config is whichever arm wins Stage 2 (§7): `A2_global_layer` (`BASELINE`), `S2_cfc_v3` (`VECTOR`), or `S2_cfc_delta` (`MATRIX`).

## 3. Decisions

| # | Decision | By | Why |
|---|---|---|---|
| R1 | Two new dev-budget arms (`V` and `M`, 3 seeds each, 6 runs) against reused `G` (`m2-a2-glob-s1..3`) | owner | Isolates how much gain comes from upgrading continuous-time dynamics (`V`: decoupled decay/write + 2D oscillators, `O(d)` state) versus adding associative matrix state (`M`), while reusing `G` saves ~46.5 GPU-h. |
| R2 | `M` uses continuous-time `Δ`-DeltaRule (`d_state = 32`), not linear `Δ`-SSD or `d_state = 64` | owner | Householder erasure along `k̂_t` prevents key interference in compact `d_state = 32`, keeping Target v1's total fp32 matrix state under `6 MiB` so it co-resides in the 5070 Ti's `48 MiB` L2 cache alongside Stage 4's `30–38 MiB` MTP drafter. |
| R3 | Iso-parameter / iso-weight-bytes match to `G` (`110.02M`) via `d_inner` | owner | Active weight parameters determine batch-1 DRAM bytes/token. Matching `V` (`d_inner = 1152`, `+0.151%`) and `M` (`d_inner = 864`, `−0.213%`) to `G` (`110.02M`) ensures any loss gain comes from the recurrent mechanism, not extra weight bytes. |
| R4 | Qualifying-arm (`d ≥ bar` vs. `G`) + `bar` step-up rule (`M` over `V` requires `d_M − d_V ≥ bar`) | owner | Guarantees any winner is statistically proven `≥ bar` better than `G`, stays monotone in `(d_V, d_M)`, and requires `M` to earn its `~24×`–`27×` larger recurrent state and M3/M4 kernel complexity by at least `bar` over `V`. |
| R5 | Sibling mixer types (`cfc_v3`, `cfc_delta`) leaving `cfc` untouched | designer, owner agreed | Keeps `A0` and `G` bit-identical (`tests/test_a0_identity.py`), avoids flag clutter in `cfc.py`, and lets `trainer.py`'s `run_identity` record `"mixer": "cfc_v3"` / `"cfc_delta"` in `final_eval.json` without trainer changes. |
| R6 | All gates (`λ_t`, `β_t`, `γ_t`) are per-head (`ℝ^H`) and strictly input-only ([ADR-0001](../../decisions/0001-input-only-gates.md)) | designer | `Δ`-DeltaRule's rank-1 Householder factor `(I − β_t k̂_t k̂_tᵀ)` requires scalar `β_t` per head; sharing identical per-head `(λ_t, β_t, γ_t)` gates across `V` and `M` makes `V → M` a clean vector-vs-matrix comparison and adds only `+0.15%` params on `V`. |
| R7 | Nyquist-bounded oscillator velocity `γ_t = tanh(W_ω x_t + b_ω)` over fixed geometric `θ_m ∈ [2π / 4096, π]`, `W_ω = 0, b_ω = 0` at init | designer | Bounding `|γ_t| < 1` with `θ_max = π` prevents discrete-time aliasing above Nyquist while reaching exact parity flip `R(±π) = −I₂` as `|γ_t| → 1`; `W_ω = b_ω = 0` starts step 0 at pure decay `R(0) = I` with unit `tanh'(0) = 1` gradient flow. |
| R8 | Step-0 write bias `b_β = logit(sqrt(1 − a_0²))` (`W_β = 0`), paired with per-head `HeadRMSNorm` | designer | Starts every head at Griffin's balanced step-0 input scale (`0.045 … 0.436`), while allowing `W_β` to decouple `β_t → 1` on salient tokens; `HeadRMSNorm` prevents slow heads with large writes from dominating fast heads at readout. |
| R9 | Chunk-local co-rotating frame (`SCAN_CHUNK = 64`) in real `fp32` for both `head_oscillator_scan` and `head_delta_scan` | designer, owner agreed | `2×2` rotations commute with scalar head decay and preserve `‖k̂_t‖₂ = 1`. Resetting cumulative phase `Φ_t` every 64 tokens avoids `complex64`, eliminates 32k+ angle drift, adds zero phase fields to `MixerState`, and matches sequential `float64` loops to machine precision. |
| R10 | Batched `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)` for the decayed WY system `(I + Γ)` | designer | Benchmarked on this RTX 5070 Ti at `1.51 ms`/layer fwd+bwd (`B=2, T=4096, H=12`) with `1.4e-6` fp32 error on adversarial 64-token repeated keys (`β = 0.99`), faster and simpler than manual block-inversion (`4.20 ms`/layer). |
| R11 | Freeze Stage 1's `deluge/eval/m2.py` untouched; put Stage 2's pre-registered rule in `deluge/eval/m2_s2.py` | designer | Preserves `docs/results/m2.md`'s invariant that `git diff 9323b7f -- deluge/eval/m2.py` remains empty, while extending `scripts/m2_verdict.py` with subcommand `s2` writing `<!-- m2_verdict:s2 -->`. |

## 4. Scope

**In stage 2:**
- `HeadRMSNorm` (`deluge/model/norm.py`) and oscillator/write initialisers (`deluge/model/init.py`).
- Pure-PyTorch reference sequential scans (`deluge/kernels/reference/oscillator_scan.py`, `deluge/kernels/reference/delta_scan.py`) and chunked `fp32` training scans (`deluge/kernels/oscillator_scan.py`, `deluge/kernels/delta_scan.py`).
- `CfCV3Mixer` / `CfCV3` (`cfc_v3`) and `CfCDeltaMixer` / `CfCDelta` (`cfc_delta`), config invariants and derived parameter counts (`deluge/config.py`), and ablation configs `configs/ablations/S2_cfc_v3.yaml` and `configs/ablations/S2_cfc_delta.yaml`.
- `Block._finish` 4-D `state_rms` support and `Model.no_weight_decay` `"S0"` coverage.
- Frozen Stage 2 verdict module (`deluge/eval/m2_s2.py`), CLI (`scripts/m2_verdict.py s2`), analysis script (`scripts/m2_s2_analysis.py`), and `docs/results/m2.md` Stage 2 marker section.
- Two 80-step rehearsals on the local RTX 5070 Ti, followed by the six-run dev batch (`configs/local/runs.yaml`).

**Not in stage 2:** YOCO KV sharing, `n_sink` sweep, `LayerSkip` (Stage 3); Recurrent CfC-MTP drafter (Stage 4); Triton kernels or kernel registry (M3); int4 quantisation or CUDA-graphed decode engine (M4); training or evaluating past `4,096` tokens.

**Non-goals.** Sweeping `d_state`, frequency-bank bounds `period_max`, or per-channel `β_t` at dev scale. Each arm tests one clean point in design space at matched weight bytes.

**Anti-goals** (failure even if the code runs):
- Any gate (`λ_t`, `β_t`, `γ_t`) depending on `h_{t−1}` or `S_{t−1}`, violating [ADR-0001](../../decisions/0001-input-only-gates.md).
- Any change to `CfC` (`type: cfc`), `A0_scan_only.yaml`, `A2_global_layer.yaml`, or `deluge/eval/m2.py`.
- Comparing `V` or `M` against `G` across different GPU models, drivers, PyTorch/CUDA builds, or `micro_batch` without an explicit `--accept-platform` record.
- Modifying `deluge/eval/m2_s2.py` or adding unplanned extension runs after any Stage 2 dev run starts.

## 5. Model and kernel changes

### 5.1 Shared continuous-time head gates (input-only, ADR-0001)

Given pre-normed block input `x_t ∈ ℝ^{d_model}` (`[B, T, d_model]`) and optional step gap `Δ_t` (`None` means `Δ_t = 1`; when `cfg.delta_aware` is `False`, `Δ_t` is pinned to `1` even if `delta` is passed):

1. **Decay rate (`λ_t ∈ ℝ^H`, `fp32`):**
   ```
   λ_t     = softplus(W_f x_t + b_f)
   log a_t = −Δ_t · λ_t ≤ 0,    a_t = exp(log a_t) ∈ (0, 1]
   ```
   Initialised identically to M1 (`W_f = 0`, `b_f = softplus⁻¹(λ_0)` on the geometric grid from `−ln a_max` to `−ln a_min`).

2. **Decoupled selective write (`β_t ∈ (0, 1)^H`, `fp32`):**
   ```
   β_t = sigmoid(W_β x_t + b_β)
   ```
   Initialised with `W_β = 0` and `b_β = logit(sqrt(1 − a_0²))` where `a_0 = exp(−λ_0)` on the initial geometric grid (`logit(p) = ln(p) − ln(1 − p)` computed in `float64` via `expm1` for precision near `a_0 = 0.999`, then cast to `float32`). At step 0 with `Δ_t = 1`, `β_0 = sqrt(1 − a_0²)` matches v0.2's initial input scale per head; once `W_β` updates, `β_t` and `a_t` move independently.

3. **2D damped-oscillator angular step (`ω_t`, `fp32`):**
   For `M_pairs` 2D pairs per head (`M_pairs = P / 2` in `V`; `M_pairs = d_state / 2 = 16` in `M`), register a non-trainable `fp32` buffer `θ ∈ ℝ^{M_pairs}` spaced geometrically from `θ_0 = π` down to `θ_{M_pairs−1} = 2π / period_max` (`[π]` if `M_pairs == 1`):
   ```
   θ_m      = π · (2 / period_max)^{m / (M_pairs − 1)},   m = 0, …, M_pairs − 1
   γ_t      = tanh(W_ω x_t + b_ω) ∈ (−1, 1)^H
   ω_{t,h,m} = Δ_t · γ_{t,h} · θ_m
   ```
   Initialised with `W_ω = 0` and `b_ω = 0` (`γ_t = 0`, `ω_t = 0` at step 0).

4. **2D rotation operator `rot(z, φ)`:**
   For any tensor `z` whose last dimension has even length `2 · M_pairs`, split adjacent pairs `(z_0, z_1) = (z[..., 2m], z[..., 2m + 1])`:
   ```
   rot(z, φ)_{..., 2m}     = z_0 cos(φ_m) − z_1 sin(φ_m)
   rot(z, φ)_{..., 2m + 1} = z_0 sin(φ_m) + z_1 cos(φ_m)
   ```
   `rot(rot(z, φ), −φ) = z`, `‖rot(z, φ)‖₂ = ‖z‖₂`, and `rot(rot(z, φ_1), φ_2) = rot(z, φ_1 + φ_2)`.

5. **Per-head readout normalisation (`HeadRMSNorm`):**
   `HeadRMSNorm(n_heads=H, head_dim=P, eps=1e-6)` is strictly shape-preserving on flattened tensors `[..., H · P] -> [..., H · P]` (avoiding the `(B, 1, P)` rank ambiguity between `[B, T=1, H·P]` and `[B, H=1, P]` when `H = 1`): internally it views the trailing dimension as `(H, P)`, computes RMS in `fp32` over `dim=-1` (`P`), flattens back to `[..., H · P]`, multiplies by a 1-D trainable gain `weight ∈ ℝ^{H · P}` (`1`-init), and casts back to the input dtype (`fp32` on scan outputs before `F.silu(W_g(x))` and `W_out`).

Both `CfCV3` and `CfCDelta` expose `decay(x) -> λ [B, T, H]` in `fp32`, satisfying `Block.recurrent` (`hasattr(self.mixer, "decay")`) for `EvalAccumulator` and M1 §7.3's stability monitors.

### 5.2 Arm 1: Vector v0.3 CfC (`cfc_v3`) and `head_oscillator_scan`

**Equations (`deluge/model/mixers/cfc_v3.py`):**
```
v_t   = SiLU(DWConv_k4(W_v x_t))                         ∈ ℝ^{H × P}
h_t,h = exp(log a_{t,h}) · rot(h_{t−1,h}, ω_{t,h}) + β_{t,h} v_{t,h}
y_t   = W_out(HeadRMSNorm(h_t) ⊙ SiLU(W_g x_t + b_g))
```
Starts from learned `h_0 ∈ ℝ^{d_inner}` (`0`-init) and `conv_buf0 ∈ ℝ^{(k−1) × d_inner}` (`0`-init, in `NO_DECAY_SUFFIXES`), `W_g = 0, b_g = 1.278`, `DWConv_k4` identity on the current-token tap, `W_v` normal `STD`, `W_out` normal `out_std`.

**Reference twin (`deluge/kernels/reference/oscillator_scan.py`):**
`sequential_oscillator_scan(log_a [B,T,H], omega [B,T,H,P/2], bv [B,T,H*P], h0 [B,H*P]) -> (states [B,T,H*P], h_last [B,H*P])` executes the recurrence one token at a time in `fp32`.

**Training scan (`deluge/kernels/oscillator_scan.py`):**
`head_oscillator_scan(log_a, omega, bv, h0, chunk=64)` runs in `fp32` with `autocast` disabled:
1. Pad `time` to a multiple of `chunk` with `log_a = 0`, `omega = 0`, `bv = 0`. Reshape into `N` chunks of `C = chunk`.
2. Within each chunk, compute cumulative log-decay `L_t = cumsum(log_a, dim=-1)` (`[B, H, N, C]`) and chunk-local cumulative phase `Φ_t = cumsum(omega, dim=3)` (`[B, H, N, C, P/2]`).
3. Pre-rotate `x̃ = rot(bv_chunk, −Φ)` (`[B, H, N, C, P]`), build causal scalar head decay `D_{t,s} = exp(L_t − L_s)` (`s > t` masked to `−∞` before `exp`, `[B, H, N, C, C]`), and compute rotated intra-chunk response `w = rot(D @ x̃, +Φ)` (`[B, H, N, C, P]`).
4. Unbind chunk-end carries `c_n = exp(L_{n, C−1})`, `Φ_{n, C−1}`, and `w_{n, C−1}` before looping `n = 0 … N−1`: record `h_start[n] = state`, update `state = c_n · rot(state, +Φ_{n, C−1}) + w_{n, C−1}`.
5. Combine `states = w + exp(L).unsqueeze(-1) · rot(h_start.unsqueeze(3), +Φ)`, unpad to `:time`, and return `(states, states[:, −1])`.

### 5.3 Arm 2: Matrix v0.3 CfC (`cfc_delta`) and `head_delta_scan`

**Equations (`deluge/model/mixers/cfc_delta.py`):**
With `d_k = cfg.d_state = 32` and `P = d_inner // H`:
```
[v_raw, q_raw, k_raw] = SiLU(DWConv_k4([W_v x_t, W_q x_t, W_k x_t]))
k̂_{t,h} = F.normalize(k_{raw,t,h}, p=2, dim=-1, eps=1e-6)  ∈ ℝ^{d_k}   (fp32 L2-normalised)
q̂_{t,h} = F.normalize(q_{raw,t,h}, p=2, dim=-1, eps=1e-6)  ∈ ℝ^{d_k}   (fp32 L2-normalised)
S'_{t,h} = exp(log a_{t,h}) · rot(S_{t−1,h}, +ω_{t,h})   ∈ ℝ^{P × d_k} (rot along last dim d_k)
S_{t,h}  = S'_{t,h} + β_{t,h} (v_{raw,t,h} − S'_{t,h} k̂_{t,h}) k̂_{t,h}ᵀ
u_{t,h}  = S_{t,h} q̂_{t,h}                               ∈ ℝ^P
y_t      = W_out(HeadRMSNorm(u_t) ⊙ SiLU(W_g x_t + b_g))
```
Starts from learned `S0 ∈ ℝ^{H × P × d_k}` (`0`-init, in `NO_DECAY_SUFFIXES`) and `conv_buf0 ∈ ℝ^{(k−1) × (d_inner + 2·H·d_k)}` (`0`-init, in `NO_DECAY_SUFFIXES`). `W_v, W_q, W_k` are `bias=False` with `normal_(STD)`; `DWConv_k4` starts as identity on the current-token tap across all `d_inner + 2·H·d_k` channels.

**Reference twin (`deluge/kernels/reference/delta_scan.py`):**
`sequential_delta_scan(log_a [B,T,H], beta [B,T,H], omega [B,T,H,d_k/2], q [B,T,H,d_k], k [B,T,H,d_k], v [B,T,H,P], s0 [B,H,P,d_k]) -> (outs [B,T,H*P], s_last [B,H,P,d_k])` executes the lab-frame loop token by token in `fp32`.

**Training scan (`deluge/kernels/delta_scan.py`):**
`head_delta_scan(log_a, beta, omega, q, k, v, s0, chunk=64)` runs in `fp32` with `autocast` disabled:
1. Pad `time` to a multiple of `chunk` with `log_a = 0`, `beta = 0`, `omega = 0`, `q = 0`, `k = 0`, `v = 0` (at `beta = 0, log_a = 0, omega = 0`, padded positions leave `S` unchanged). Reshape into `N` chunks of `C = chunk`.
2. Compute `L = cumsum(log_a, dim=-1)` (`[B, H, N, C]`) and chunk-local phase `Φ = cumsum(omega, dim=3)` (`[B, H, N, C, d_k/2]`). Rotate keys and queries into the chunk-local co-rotating frame: `K̃ = rot(k_chunk, −Φ)`, `Q̃ = rot(q_chunk, −Φ)` (`[B, H, N, C, d_k]`).
3. Build pairwise log-decay differences `ΔL_{t,s} = L_t − L_s`:
   - `D_strict = exp(ΔL masked to −∞ for s ≥ t)` (strictly lower-triangular),
   - `D_causal = exp(ΔL masked to −∞ for s > t)` (lower-triangular including diagonal `1`).
4. Form `Γ = beta.unsqueeze(-1) * D_strict * (K̃ @ K̃ᵀ)` (`[B, H, N, C, C]`) and solve the unit lower-triangular WY system across all chunks at once:
   ```
   (I_C + Γ) [U | W] = [beta.unsqueeze(-1) * V | (beta * exp(L)).unsqueeze(-1) * K̃]
   ```
   via `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)`, yielding `U ∈ ℝ^{B×H×N×C×P}` and `W ∈ ℝ^{B×H×N×C×d_k}`.
5. Precompute end-decayed keys `K̄ = exp(L_{..., −1:} − L).unsqueeze(-1) * K̃`, chunk drive `B_chunk = Uᵀ @ K̄` (`[B, H, N, P, d_k]`), and chunk transition `A_chunk = Wᵀ @ K̄` (`[B, H, N, d_k, d_k]`). Unbind `c_n = exp(L_{..., −1})`, `Φ_{n, C−1}`, `A_n`, `B_n` before looping `n = 0 … N−1`:
   - Record `S_starts[n] = S`,
   - `S̃_end = c_n[..., None, None] * S − S @ A_n + B_n`,
   - `S = rot(S̃_end, +Φ_{n, C−1}.unsqueeze(-2))` (un-rotating back to the lab frame; when `pad > 0`, the padded tail tokens have `log_a = beta = omega = 0`, so `S_curr` after chunk `N−1` equals the true state at `T−1`).
6. Compute all token readouts in parallel:
   ```
   Z = U − W @ S_startsᵀ                                        ∈ ℝ^{B×H×N×C×P}
   Y = (exp(L).unsqueeze(-1) * Q̃) @ S_startsᵀ + (D_causal * (Q̃ @ K̃ᵀ)) @ Z
   ```
   Permute `Y` to `[B, N, C, H, P]`, reshape to `[B, N·C, H·P]`, slice `[:, :time]`, and return `(outs, S_curr)`.

### 5.4 Parameter and state accounting

Derived by `ModelConfig.params()` in `deluge/config.py` (`d_model = 768`, `n_units = 3` → 9 C-slots + 3 A-slots, `H = 12`, `conv_kernel = 4`, `global_layers = (1,)`, `summary_sources = ()`, `d_ff = 2048`):

| Arm | Config | `mixer.type` | `P` (`d_inner`) | `d_state` | Total Params | vs. `G` | Dev State (`fp32`, 9 C-layers) | Target v1 State (`fp32`, 18 C-layers, `H=16`) |
|---|---|---|---|---|---|---|---|---|
| `G` (baseline) | `A2_global_layer.yaml` | `cfc` | `96` (`1152`) | — | `110,017,644` | — | `40.5 KiB` | `216.0 KiB` (`P=192, d_inner=3072`) |
| `V` (vector v0.3) | `S2_cfc_v3.yaml` | `cfc_v3` | `96` (`1152`) | — | `110,183,748` | `+0.151%` | `40.5 KiB` | `216.0 KiB` (`P=192, d_inner=3072`) |
| `M` (matrix v0.3) | `S2_cfc_delta.yaml` | `cfc_delta` | `72` (`864`) | `32` | `109,783,716` | `−0.213%` | `972.0 KiB` (`0.95 MiB`) | `5.91 MiB` (`P=168, d_inner=2688`, `−0.14%` params vs. v1) |

Per-C-layer parameter formulas in `deluge/config.py`:
- `CfCV3Mixer.params(d)`: `d·di + 3·(d·H + H) + (d·di + di) + di·d + di + di + k·di + (k − 1)·di + d` (`2,694,180` on Dev).
- `CfCDeltaMixer.params(d)` (`qk = H·d_state`, `cw = di + 2·qk`): `d·di + 2·d·qk + 3·(d·H + H) + (d·di + di) + di·d + di·d_state + di + k·cw + (k − 1)·cw + d` (`2,649,732` on Dev).

### 5.5 Configs, state, and `A0`/`G` path unchanged

- **`deluge/config.py`:** Add `CfCV3Mixer` and `CfCDeltaMixer` to `MIXER_TYPES` (`"cfc_v3"`, `"cfc_delta"`), exposing `channels_per_decay_head`, `state_width` (`d_inner` for `CfCV3Mixer`, `d_inner * d_state` for `CfCDeltaMixer`), and `uses_delta` (`delta_aware`). Both validate `n_decay_heads >= 1`, `d_inner % n_decay_heads == 0`, `_check_decay_range(a_min, a_max)`, `conv_kernel >= 1`, and `2.0 <= period_max < math.inf`. `CfCV3Mixer` validates `d_inner >= 2 * n_decay_heads` and `(d_inner // n_decay_heads) % 2 == 0`; `CfCDeltaMixer` validates `d_inner >= n_decay_heads`, `d_state >= 2`, and `d_state % 2 == 0`. `ModelConfig.__post_init__` rejects non-empty `summary_sources` when `mixer` is `CfCV3Mixer` or `CfCDeltaMixer`.
- **`MixerState` (`deluge/model/state.py`):** Fields `(h, conv_buf, gap)` are unchanged. For `CfCDelta`, `h` has shape `[B, H, P, d_state]` and `conv_buf` has shape `[B, k − 1, d_inner + 2·H·d_state]`.
- **`Block` & `Model` (`deluge/model/block.py`, `deluge/model/model.py`):**
  - `Block._finish` computes `state.h.float().flatten(1).pow(2).mean(dim=-1).sqrt()` so 2-D vector states are bit-identical and 4-D matrix states reduce over `(H, P, d_state)`.
  - `NO_DECAY_SUFFIXES = ("conv_buf0", "sink_k", "sink_v", "S0")`.
- **Configs:**
  - `configs/ablations/S2_cfc_v3.yaml`: `extends: A2_global_layer.yaml`, sets `mixer: {type: cfc_v3, d_inner: 1152, n_decay_heads: 12, conv_kernel: 4, delta_aware: true, a_min: 0.9, a_max: 0.999, period_max: 4096.0}`.
  - `configs/ablations/S2_cfc_delta.yaml`: `extends: A2_global_layer.yaml`, sets `mixer: {type: cfc_delta, d_inner: 864, n_decay_heads: 12, d_state: 32, conv_kernel: 4, delta_aware: true, a_min: 0.9, a_max: 0.999, period_max: 4096.0}`.
- **`A0` and `G` unchanged:** `CfCMixer`, `CfC`, `head_chunked_scan`, `A0_scan_only.yaml`, and `A2_global_layer.yaml` are untouched, and `tests/test_a0_identity.py` continues to pass bit-for-bit on CPU and CUDA.

## 6. Runs

### 6.1 Rehearsals (before the batch)

Two 80-step runs of `configs/train/rehearse.yaml` on the local RTX 5070 Ti (`micro_batch: 2`, `export: true`):
- `rehearse-m2-vec` (`configs/ablations/S2_cfc_v3.yaml`), stopped once mid-run via `systemctl --user stop` and resumed to verify checkpoint/resume integrity with the new parameters and buffers;
- `rehearse-m2-mat` (`configs/ablations/S2_cfc_delta.yaml`), testing 4-D `S0` checkpointing, `solve_triangular` under `fp16` autocast + `GradScaler`, and VRAM headroom.

Both rehearsals pass when:
- the run exits `0` with `final_eval.json`, and the export workflow commits its telemetry and uploads its HF checkpoint with matching `sha256`;
- `peak_reserved_gib ≤ 14.5` on the 15.9 GiB RTX 5070 Ti;
- `platform.json` matches `m2-a2-glob-s1` session 1;
- `tokens_per_second` is recorded and the batch's GPU-hours are re-estimated;
- `python scripts/m2_verdict.py --dry-run <run>` parses it cleanly.

### 6.2 The batch

Dev budget (`2.26B` tokens, `8,621` steps), `data: HeyLain/deluge-long4k:train.bin`, `gpu: RTX 5070 Ti`, `micro_batch: 2`, `export: true`, queued in interleaved seed order on the local runner:

| Run | Model | Train | Role |
|---|---|---|---|
| `m2-s2-vec-s1` | `configs/ablations/S2_cfc_v3.yaml` | `configs/train/dev.yaml` | `V` seed 1234 |
| `m2-s2-mat-s1` | `configs/ablations/S2_cfc_delta.yaml` | `configs/train/dev.yaml` | `M` seed 1234 |
| `m2-s2-vec-s2` | `configs/ablations/S2_cfc_v3.yaml` | `configs/train/dev_seed2.yaml` | `V` seed 4321 |
| `m2-s2-mat-s2` | `configs/ablations/S2_cfc_delta.yaml` | `configs/train/dev_seed2.yaml` | `M` seed 4321 |
| `m2-s2-vec-s3` | `configs/ablations/S2_cfc_v3.yaml` | `configs/train/dev_seed3.yaml` | `V` seed 7777 |
| `m2-s2-mat-s3` | `configs/ablations/S2_cfc_delta.yaml` | `configs/train/dev_seed3.yaml` | `M` seed 7777 |

Baseline `G` is read from `m2-a2-glob-s1..3`.

**Cost.** `G` ran at `40.9–41.0k tok/s` (`15.5 h/run`). `V` adds two tiny `[768, 12]` projections and elementwise sin/cos (`~39–40k tok/s`, `~16 h/run`). `M` adds `solve_triangular` (`~1.5 ms`/layer fwd+bwd) and WY chunk matmuls at smaller `P = 72` (`~34–37k tok/s`, `~17–18.5 h/run`). Six dev runs + two rehearsals total `~100–105 GPU-h` (~4.3 days continuous). Hugging Face storage grows by ~10.6 GB (eight ~1.32 GB checkpoints); verify HF account quota before queueing.

## 7. The pre-registered rule

Fixed in `deluge/eval/m2_s2.py` and committed before any Stage 2 run starts. The metric is the final full-set held-out loss in nats (M1 §7.1). Stability (M1 §7.3, unchanged: finite losses, zero non-finite in-run evals, `subset_loss ≤ best_in_run_subset + 0.02`, no layer with all heads `< 0.5` or `> 0.9999`, `skipped_steps ≤ 1%`) is judged first across all nine runs (`G`, `V`, `M` × 3 seeds). If any of the nine runs is unstable, the outcome is `"no verdict"`: debug, fix, and rerun under new names.

1. For each arm `X ∈ {G, V, M}`, `s_X` is the sample standard deviation (`n − 1`) of its three `full_loss` values. `s = max(s_G, s_V, s_M)`, `noise = max(√2 · s, 0.01)`, and `bar = 2 · noise / √3` (`0.011547` nats when the `0.01` floor binds).
2. Gains from 3-seed means (positive = beats the comparator, comparisons carry `EPS = 1e-12` so boundary values satisfy `≥`):
   - `d_V = mean(G) − mean(V)`
   - `d_M = mean(G) − mean(M)`
   - `d_MV = mean(V) − mean(M)` (computed directly from `mean(V)` and `mean(M)` rather than `d_M − d_V` so `mean(G)` rounding cannot perturb `d_MV` by `±1 ulp` at `bar` boundaries)
3. Qualification and step-up tests:
   - `V` helps iff `d_V ≥ bar − EPS`.
   - `M` helps iff `d_M ≥ bar − EPS`.
   - `M` beats `V` by the bar iff `d_MV ≥ bar − EPS`.
4. Outcome for Stage 3 and M3's recurrent core:
   - If `V` helps (`d_V ≥ bar − EPS`): **`MATRIX`** if `M` beats `V` by the bar (`d_MV ≥ bar − EPS`), else **`VECTOR`**.
   - If `V` does not help (`d_V < bar − EPS`): **`MATRIX`** if `M` helps (`d_M ≥ bar − EPS`), else **`BASELINE`**.
5. There are no extension runs.

Note on monotonicity (R4). Fixing `d_V` and lowering `mean(M)` (increasing `d_M`) can only move the outcome `BASELINE → MATRIX` or `VECTOR → MATRIX`. Fixing `d_M` and lowering `mean(V)` (increasing `d_V`) can only move `BASELINE → VECTOR` (when `d_M < bar`) or `MATRIX → VECTOR` (once `V` both clears `bar` over `G` and comes within `< bar` of `M`, capturing the gain without matrix state). No arm can ever win without clearing `bar` over `G`.

What the outcomes mean:
- **`MATRIX`:** `S2_cfc_delta` becomes Stage 3's base config and Target v1's recurrent core (`P = 168, d_inner = 2688, d_state = 32` on Target v1); M3 builds a Triton WY `Δ`-DeltaRule chunked scan alongside single-step fused decode in M4.
- **`VECTOR`:** `S2_cfc_v3` becomes Stage 3's base config and Target v1's recurrent core (`d_inner = 3072`); M3 builds the co-rotating oscillator Triton scan with `O(d_inner)` vector state.
- **`BASELINE`:** `A2_global_layer` (`G`, v0.2 CfC) stands as Stage 3's base config; neither upgrade cleared the bar at 4k / 2.26B tokens.

## 8. Reported measures (not part of the rule)

`scripts/m2_s2_analysis.py` (extending `deluge/eval/probes.py`), run on the local RTX 5070 Ti against the exported telemetry and checkpoints on `heldout.bin` (first 488 pieces unless stated):

- **Position buckets and in-run trajectories:** `[0, 512)`, `[512, 1536)`, and `[1536, 4096)` across `G`, `V`, and `M`, showing whether gains appear inside the 512-token local window (expressivity/state-tracking) as well as across windows.
- **Context curve (`K ∈ {0, 256, 512, 1024, 2048, 3584}`):** Loss on `[3584, 4096)` both on the full trained models (block 8 global) and with block 8 temporarily restricted to `window = 512` at eval time, isolating how much far-context signal the recurrent state carries when global attention's far lookup is masked off.
- **Passkey and two-write key-overwrite probe:**
  1. Stage 1's single-passkey probe (`d ∈ {256, 1024, 2048, 3584}`).
  2. A two-write overwrite probe placing an initial 5-digit assignment at distance `d_1` and an updated assignment to the same key at distance `d_2 < d_1` (`(d_1, d_2) ∈ {(384, 128), (1536, 256), (3072, 1024), (3584, 2048)}`, evaluated both full and with block 8 clamped to `W = 512`; `(3584, 2048)` puts both writes strictly beyond the 3-hop `3 × 512 = 1,536`-token stacked SWA cone), reporting `(gain_updated, gain_stale, gain_updated − gain_stale)` in nats/digit separately so amnesia (`0, 0`), linear superposition (`+c, +c`), and targeted `Δ`-DeltaRule erasure (`+c, 0`) are distinguishable.
- **Gate and oscillator telemetry:** Per-layer decay memory `1 / (1 − a)` (median and longest head), write gate `β_t` mean / p95 / Pearson correlation with `a_t` across held-out tokens (measuring actual decay-write decoupling), and oscillator velocity `|γ_t|` mean / p95 plus learned bias drift `|tanh(b_ω)|`.

## 9. Verdict script and writeup

- `deluge/eval/m2.py` stays untouched (`git diff 9323b7f -- deluge/eval/m2.py` empty).
- `deluge/eval/m2_s2.py` defines `S2_GLOB = ("m2-a2-glob-s1", "m2-a2-glob-s2", "m2-a2-glob-s3")`, `S2_VEC = ("m2-s2-vec-s1", "m2-s2-vec-s2", "m2-s2-vec-s3")`, `S2_MAT = ("m2-s2-mat-s1", "m2-s2-mat-s2", "m2-s2-mat-s3")`, `ROLES` checking `(mixer, total_tokens, seed, summary_sources, global_layers)`, `s2_verdict(glob, vec, mat)`, and `render_s2(runs, verdict)` printing all values to 6 decimal places plus the boolean tests (`V helps (d_V >= bar)`, `M helps (d_M >= bar)`, `M beats V by bar (d_MV >= bar)`) and `**S2: <OUTCOME>.**`.
- `scripts/m2_verdict.py` accepts `choices=("a2", "s2")`. `platform_check` parameterises its baseline label (`"A0"` for `a2`, preserving character-identical `a2` output; `"G"` for `s2`, printing ``ran on G's (`m2-a2-glob-s1` session 1)``) and design reference string. `python scripts/m2_verdict.py s2` runs the same role, dataset, duplicate-run, and `platform_check` checks as `a2`, and writes between `<!-- m2_verdict:s2 -->` and `<!-- /m2_verdict:s2 -->` in `docs/results/m2.md`.
- `docs/results/m2.md` appends a `## Stage 2: v0.3 recurrent core` section containing the `<!-- m2_verdict:s2 -->` block, followed after the batch by hand-written reading, reported measures, rehearsals, and caveats (including the `+0.151%` / `−0.213%` parameter offsets, unpaired init random streams across `G`/`V`/`M` due to added gate/key projections, 4k sequence length, and pure-PyTorch scan throughput vs. M3 Triton).

## 10. Spec and doc updates

- `docs/results/m2.md`: add Stage 2 header and `<!-- m2_verdict:s2 -->` placeholder block before runs start; fill prose after verdict.
- `configs/local/runs.yaml`: append Stage 2 rehearsals (`rehearse-m2-vec`, `rehearse-m2-mat`), then the six Stage 2 dev runs once rehearsals pass.
- `docs/project-structure.md`: list the new mixer files, reference/chunked scans, `deluge/eval/m2_s2.py`, and `scripts/m2_s2_analysis.py`.
- `docs/cfc-hybrid-spec.md`: after the verdict, update §0 claim 1, §3, and §13 Stage 2 with the measured Stage 2 outcome.

## 11. Testing

- **Scan parity (`tests/test_oscillator_scan.py`, `tests/test_delta_scan.py`):** Forward and backward (`autograd.gradcheck` / `float64` twin comparison) parity between `head_oscillator_scan` / `head_delta_scan` and their `sequential_*` reference twins across multiple `(B, T, H, P, chunk)` shapes, including ragged `T % chunk != 0`, non-unit random `Δ_t`, fast decays (`a < 0.2`, testing pre-`exp` masking), slow decays (`a = 0.9999`), full Nyquist rotation (`|ω| = π`), and adversarial 64-token repeated keys at `β = 0.99`.
- **Mixer invariants (`tests/test_mixers.py`):**
  - Split-sequence continuation (`split ∈ {1, 37, 64, 99}`) for `cfc_v3` and `cfc_delta`, proving chunk-local phase resets and `MixerState` (`h`/`S` + fused `conv_buf`) continue a sequence seamlessly across arbitrary mid-chunk and chunk-edge boundaries.
  - Per-token equation match against standalone `by_hand` loops reading module weights directly.
  - Step-0 initialisation checks (`W_f = W_β = W_ω = W_g = 0`, `b_β` gives `β_0 = sqrt(1 − a_0²)`, `γ_0 = 0`, `h0 = 0` / `S0 = 0`, `DWConv` identity, non-zero step-0 gradients into `W_f, W_β, W_ω, b_ω`).
  - **ADR-0001 check:** Autograd test on `perturbed(...)` weights (non-zero `W_f, W_β, W_ω`) asserting `∂(λ_t, β_t, γ_t) / ∂x_s == 0` for `s ≠ t` and `∂(λ_t, β_t, γ_t) / ∂state.h == 0` (gates depend on current `x_t` only, never recurrent state `h_{t−1}` / `S_{t−1}`).
  - `delta_aware=False` pins `Δ_t = 1` even when non-unit `delta` is passed.
- **Assembled model & config (`tests/test_model.py`, `tests/test_config_invariants.py`, `tests/test_a0_identity.py`):**
  - Meta-device exact parameter count match (`sum(p.numel()) == cfg.params().total`) for `S2_cfc_v3` (`110,183,748`) and `S2_cfc_delta` (`109,783,716`), uniform-loss starting range, and residual output-projection depth scaling (`STD / sqrt(2 · n_blocks)`).
  - Tiny model single-batch overfitting, `reduction="none"` monitor shapes (`decay_lambda [B, 9, 12]`, `state_rms [B, 9]`), `"S0"` in `no_weight_decay()`, `ConfigError` when combining `summary_sources` with `cfc_v3`/`cfc_delta`, and CUDA `fp16` autocast + `GradScaler` step with finite gradients on every parameter.
  - `tests/test_a0_identity.py` passes unchanged, and `git diff 9323b7f -- deluge/eval/m2.py` is empty.
- **Verdict & analysis (`tests/test_m2_s2_verdict.py`, `tests/test_m2_s2_analysis.py`):**
  - Every `EPS` boundary (`d_V`, `d_M`, `d_MV` at `bar ± 1e-16` and `bar − 1e-6`), monotonicity across all outcome regions, noisiest-arm bar scaling, instability → `"no verdict"`, role/dataset/platform mismatches and `--accept-platform` recording, plus synthetic unit tests for the two-write overwrite probe and gate telemetry.

## 12. Risks and open items

- **fp16 / `GradScaler` stability in `M`:** All scan arithmetic, L2 key/query normalisation (`eps = 1e-6`), `solve_triangular`, and `HeadRMSNorm` run in `fp32` with `autocast` disabled; projections run in `fp16`. Rehearsal `rehearse-m2-mat` verifies zero skipped steps and `< 14.5 GiB` reserved VRAM before committing the batch.
- **Unpaired initial weight draws:** Adding `W_β, W_ω` (and `W_q, W_k, S0` in `M`, plus `d_inner = 864`) shifts the seeded RNG stream relative to `G`, so per-seed differences against `G` are unpaired (unlike `G` vs. `A0` in Stage 1). The pre-registered rule compares 3-seed arm means using the pooled maximum SD floor (`bar ≥ 0.011547` nats) and is unaffected; stated as a caveat in `m2.md`.
- **4k context ceiling in M2:** `deluge-long4k` tests 4,096-token pieces with block 8 already global. `V` and `M` therefore compete primarily on how effectively the nine recurrent blocks model local/mid-range structure (`[0, 512)` and inter-window `[512, 4096)` transformations around block 8), which is where M1's `+0.120`-nat recurrence advantage lived.
- **Wall-clock time and HF quota:** ~100–105 GPU-h and ~10.6 GB of exported checkpoints; check HF storage before starting the queue.

## 13. Left to the builder

- Whether `CfCV3` and `CfCDelta` share a small private gate helper class (`_ContinuousGatesBase`) alongside untouched `GatedScanBase` in `deluge/model/mixers/`.
- Exact sentence template for the two-write key-overwrite probe in `deluge/eval/probes.py` (fixed and unit-tested before queueing the batch).
- Subcommand dispatch cleanup inside `scripts/m2_verdict.py` so `a2` and `s2` share `platform_check`, rerun resolution, and refusal formatting without duplicating CLI boilerplate.

## Approaches considered

**Experimental arm design** (the owner chose A):
- **A. Two new iso-parameter dev arms (`V` = Vector v0.3 CfC vs. `M` = `Δ`-DeltaRule Matrix v0.3 CfC, `d_state = 32`) against reused `G`:** 6 runs, ~100–105 GPU-h. Separates the value of continuous-time gate/oscillator upgrades (`O(d)` state) from associative matrix state (`O(d · d_state)` state).
- **B. Two matrix-state arms (`Δ`-SSD vs. `Δ`-DeltaRule):** 6 runs, ~115 GPU-h. Would leave unmeasured how much of any win over `G` simply came from decoupling `β_t` and adding 2D oscillators without needing a matrix state at all.
- **C. Three-arm cumulative ladder (`decoupled` → `+ oscillator` → `+ matrix`):** 9 runs, ~155 GPU-h. Adds ~50 GPU-h on the single local card to split `V` in two, when `V`'s two additions cost `+0.15%` params combined and share one `O(d)` vector-state kernel.
- **D. 500M-token screening funnel before dev runs:** Rejected; Stage 1 showed early 200M–500M trajectories can invert by 600M+ tokens (`m2.md` §Reported measures 1).

**Oscillator and `Δ`-DeltaRule kernel formulation** (the owner chose A):
- **A. Chunk-local co-rotating frame in real `fp32` + batched `solve_triangular` WY scan (`SCAN_CHUNK = 64`):** Chosen. Keeps intra-chunk decays scalar per head, avoids `complex64`, eliminates long-context phase drift, needs no phase field in `MixerState`, and runs at `1.51 ms`/layer fwd+bwd on RTX 5070 Ti.
- **B. `torch.complex64` eigenvalue scan with unfactored per-pair frequencies:** Breaks head-shared `[64, 64]` decay matrices unless refactored into A, costs ~2–4× FLOPs in complex matmuls, and complicates `GradScaler` and M3 Triton lowering.
- **C. Feature-flagged single `CfC` class + sequential token loop for `Δ`-DeltaRule:** Touches `A0`/`G` code and slows `M` training 4–5× without Triton.
