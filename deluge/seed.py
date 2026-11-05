"""A named, reproducible seed drawn from a Mexican-hat (Marr) pattern.

This is a key expander and nothing more: the seed carries no more entropy than
the parameters, and training is no better or worse than with any other seed.
What it buys is a seed with a name and a picture, recoverable from a handful
of logged numbers.

    w(k)  = exp(-se^2 k^2 / 2) - exp(-si^2 k^2 / 2),   si = 1.6 se
    k_c^2 = 2 ln(si^2 / se^2) / (si^2 - se^2)          the kernel's peak
    S     = sum_j A_j cos(kx_j x + ky_j y + phi_j),    x = m dx, y = 2 pi n / ny
    psi_j = psi0 + j pi / J                            J = 1, 2, 3: stripes, squares, hexagons
    Q     = round((2^b - 1) (1 + S / sum A) / 2)
    seed  = first 8 bytes of SHA-256(header || Q)

Three departures from the first sketch, each a bug it would have hit:
  * ky = trunc(k_c sin psi), not round: rounding can overshoot k_c and the
    sqrt for kx goes NaN (k_c = 10.6, psi = pi/2 -> ky = 11).
  * kx takes the sign of cos psi: sqrt alone is always positive and folds the
    120-degree hexagon mode onto 60 degrees.
  * Any cell within ROUND_MARGIN of a rounding boundary is refused, since
    cos may differ by an ulp between libm builds and one flipped cell changes
    the whole hash. Log the seed itself too (signature() does) so a run never
    depends on recomputing the pattern.

numpy only, like data/stream.py, so it imports without torch.
"""

import hashlib
import math
import struct
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Tuple

import numpy as np

VERSION = 1
SIGMA_RATIO = 1.6
# Below this every ky rounds to a few small integers and the mode angles drift
# far from psi_j; at k_c < 0.5 they all round to 0 and hexagons become stripes.
MIN_KC = 8.0
# Distance, in quantization steps, a cell must keep from a .5 boundary. libm
# disagreement is ~1e-16 relative; cos arguments here stay below ~1e3.
ROUND_MARGIN = 1e-9
SHAPES = {1: "stripes", 2: "squares", 3: "hexagons"}
_TAG = b"deluge-seed-v1\0"


@dataclass(frozen=True)
class SeedPattern:
    sigma_e: float
    psi0: float
    phases: Tuple[float, ...]
    amplitudes: Tuple[float, ...]
    nx: int
    ny: int
    dx: float
    bits: int = 8

    def __post_init__(self):
        object.__setattr__(self, "phases", tuple(float(p) for p in self.phases))
        object.__setattr__(self, "amplitudes", tuple(float(a) for a in self.amplitudes))
        if not self.phases or len(self.phases) != len(self.amplitudes):
            raise ValueError("need one phase per amplitude, at least one mode")
        if any(not a > 0 for a in self.amplitudes):
            raise ValueError("amplitudes must be positive")
        if not 1 <= self.bits <= 16:
            raise ValueError("bits must be in 1..16 (Q is stored as uint16)")
        if self.sigma_e <= 0 or self.dx <= 0 or self.nx < 1 or self.ny < 1:
            raise ValueError("sigma_e, dx, nx, ny must be positive")

    @property
    def n_modes(self) -> int:
        return len(self.phases)


def critical_wavenumber(sigma_e: float) -> float:
    """Peak of the difference-of-Gaussians spectrum w(k)."""
    se2, si2 = sigma_e ** 2, (SIGMA_RATIO * sigma_e) ** 2
    return math.sqrt(2 * math.log(si2 / se2) / (si2 - se2))


def wavevectors(p: SeedPattern) -> List[Tuple[float, int]]:
    """(kx, ky) per mode: ky an integer so the pattern wraps in y."""
    kc = critical_wavenumber(p.sigma_e)
    if kc < MIN_KC:
        raise ValueError(f"k_c = {kc:.3g} < {MIN_KC}: lower sigma_e")
    out = []
    for j in range(p.n_modes):
        psi = p.psi0 + j * math.pi / p.n_modes
        ky = int(kc * math.sin(psi))            # trunc: |ky| <= k_c always
        kx = math.copysign(math.sqrt(kc * kc - ky * ky), math.cos(psi))
        if p.ny <= 2 * abs(ky):
            raise ValueError(f"ny = {p.ny} aliases ky = {ky}: need ny > {2 * abs(ky)}")
        if abs(kx) * p.dx >= math.pi:
            raise ValueError(f"dx = {p.dx} aliases kx = {kx:.3g}: need dx < {math.pi / abs(kx):.3g}")
        out.append((kx, ky))
    return out


def pattern(p: SeedPattern) -> np.ndarray:
    """S[m, n] in float64, shape (nx, ny)."""
    x = np.arange(p.nx, dtype=np.float64)[:, None] * p.dx
    y = 2 * np.pi * np.arange(p.ny, dtype=np.float64)[None, :] / p.ny
    s = np.zeros((p.nx, p.ny))
    for (kx, ky), a, ph in zip(wavevectors(p), p.amplitudes, p.phases):
        s += a * np.cos(kx * x + ky * y + ph)
    return s


def _round_checked(v: np.ndarray) -> np.ndarray:
    frac = v - np.floor(v)
    if np.any(np.abs(frac - 0.5) < ROUND_MARGIN):
        raise ValueError("a cell sits on a rounding boundary; nudge a phase")
    return np.floor(v + 0.5).astype("<u2")


def quantize(p: SeedPattern) -> np.ndarray:
    """Q[m, n] in [0, 2^b - 1], little-endian uint16."""
    v = (2 ** p.bits - 1) * 0.5 * (1 + pattern(p) / sum(p.amplitudes))
    return _round_checked(v)


def derive_seed(p: SeedPattern, index: int = 0) -> int:
    """64-bit seed; index gives independent seeds (s1, s2, ...) from one pattern."""
    header = _TAG + struct.pack("<IIIIQ", p.nx, p.ny, p.bits, p.n_modes, index)
    digest = hashlib.sha256(header + quantize(p).tobytes(order="C")).digest()
    return int.from_bytes(digest[:8], "little")


_FLOATS = ("sigma_e", "psi0", "dx")
_INTS = ("nx", "ny", "bits")


def signature(p: SeedPattern, index: int = 0) -> Dict[str, Any]:
    """What goes in the run config: exact parameters (float.hex) and the seed."""
    sig: Dict[str, Any] = {"version": VERSION, "shape": SHAPES.get(p.n_modes, f"{p.n_modes}-mode")}
    sig.update({k: float(getattr(p, k)).hex() for k in _FLOATS})
    sig.update({k: getattr(p, k) for k in _INTS})
    sig["phases"] = [x.hex() for x in p.phases]
    sig["amplitudes"] = [x.hex() for x in p.amplitudes]
    sig["index"] = index
    sig["seed"] = derive_seed(p, index)
    return sig


def from_signature(sig: Dict[str, Any]) -> Tuple[SeedPattern, int]:
    """Rebuild the pattern and check it still yields the logged seed."""
    if sig.get("version") != VERSION:
        raise ValueError(f"seed signature version {sig.get('version')} != {VERSION}")
    kw: Dict[str, Any] = {k: float.fromhex(sig[k]) for k in _FLOATS}
    kw.update({k: int(sig[k]) for k in _INTS})
    kw["phases"] = tuple(float.fromhex(x) for x in sig["phases"])
    kw["amplitudes"] = tuple(float.fromhex(x) for x in sig["amplitudes"])
    p, index = SeedPattern(**kw), int(sig["index"])
    got = derive_seed(p, index)
    if got != sig["seed"]:
        raise ValueError(f"logged seed {sig['seed']} but the pattern gives {got}")
    return p, index


assert {f.name for f in fields(SeedPattern)} == set(_FLOATS) | set(_INTS) | {"phases", "amplitudes"}
