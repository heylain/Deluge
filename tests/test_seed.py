"""The Marr-pattern seed: a named, reproducible key expander (deluge/seed.py)."""

import math

import numpy as np
import pytest

from deluge import seed as sd

# k_c * sigma_e is a constant for sigma_i = 1.6 sigma_e.
KC_SIGMA = math.sqrt(2 * math.log(1.6 ** 2) / (1.6 ** 2 - 1))


def hexagons(**over):
    base = dict(sigma_e=KC_SIGMA / 12.3, psi0=0.2, phases=(0.1, 1.3, 2.9),
                amplitudes=(1.0, 0.8, 0.6), nx=48, ny=64, dx=0.05, bits=8)
    base.update(over)
    return sd.SeedPattern(**base)


def test_critical_wavenumber_is_the_kernel_peak():
    sigma_e = 0.3
    k = np.linspace(1e-4, 20, 2_000_001)
    w = np.exp(-sigma_e ** 2 * k ** 2 / 2) - np.exp(-(1.6 * sigma_e) ** 2 * k ** 2 / 2)
    assert sd.critical_wavenumber(sigma_e) == pytest.approx(k[np.argmax(w)], abs=1e-4)


def test_wavevectors_stay_on_the_critical_circle_where_rounding_would_overshoot():
    # k_c = 10.6 and psi = pi/2: round(k_c sin psi) = 11 > k_c, and the
    # original recipe takes sqrt(10.6^2 - 11^2) -> NaN.
    p = hexagons(sigma_e=KC_SIGMA / 10.6, psi0=math.pi / 2, phases=(0.0,),
                 amplitudes=(1.0,))
    (kx, ky), = sd.wavevectors(p)
    assert math.isfinite(kx)
    assert ky == 10
    assert kx ** 2 + ky ** 2 == pytest.approx(10.6 ** 2)


def test_wavevectors_point_where_psi_points():
    # sqrt alone always gives k_x > 0, folding the 120-degree hexagon mode
    # onto 60 degrees; k_x must take the sign of cos(psi).
    for (kx, ky), j in zip(sd.wavevectors(hexagons()), range(3)):
        psi = 0.2 + j * math.pi / 3
        assert math.copysign(1, kx) == math.copysign(1, math.cos(psi))
        assert math.copysign(1, ky) == math.copysign(1, math.sin(psi))


def test_wavevectors_have_integer_k_y_so_the_pattern_wraps_in_y():
    p = hexagons()
    for _, ky in sd.wavevectors(p):
        assert float(ky).is_integer()
    s = sd.pattern(p)
    # one more column, y = 2*pi: must equal column 0
    m = np.arange(p.nx)[:, None] * p.dx
    extra = sum(a * np.cos(kx * m + ky * 2 * np.pi + ph)
                for (kx, ky), a, ph in zip(sd.wavevectors(p), p.amplitudes, p.phases))
    np.testing.assert_allclose(extra[:, 0], s[:, 0], atol=1e-9)


def test_small_critical_wavenumber_is_refused():
    # every k_y would round to 0 and the hexagons would quietly become stripes
    with pytest.raises(ValueError, match="k_c"):
        sd.wavevectors(hexagons(sigma_e=KC_SIGMA / 2.0))


def test_grid_too_coarse_to_resolve_the_pattern_is_refused():
    with pytest.raises(ValueError, match="ny"):
        sd.wavevectors(hexagons(ny=16))
    with pytest.raises(ValueError, match="dx"):
        sd.wavevectors(hexagons(dx=0.5))


def test_mismatched_or_nonpositive_amplitudes_are_refused():
    with pytest.raises(ValueError):
        hexagons(amplitudes=(1.0, 1.0))
    with pytest.raises(ValueError):
        hexagons(amplitudes=(1.0, -1.0, 1.0))


def test_quantized_pattern_uses_the_full_range_of_b_bits():
    p = hexagons(bits=6)
    q = sd.quantize(p)
    assert q.dtype == np.dtype("<u2")
    assert q.shape == (p.nx, p.ny)
    assert q.min() >= 0 and q.max() <= 63


def test_a_value_on_a_rounding_boundary_is_refused():
    # 0.5 + tiny: another libm could land on either side of it
    with pytest.raises(ValueError, match="boundary"):
        sd._round_checked(np.array([3.5 + 1e-12]))
    assert sd._round_checked(np.array([3.4, 3.6])).tolist() == [3, 4]


def test_seed_is_a_deterministic_64_bit_integer():
    p = hexagons()
    s = sd.derive_seed(p)
    assert isinstance(s, int) and 0 <= s < 2 ** 64
    assert sd.derive_seed(hexagons()) == s


def test_seed_changes_with_index_and_with_phase():
    p = hexagons()
    seeds = {sd.derive_seed(p, i) for i in range(5)}
    assert len(seeds) == 5
    assert sd.derive_seed(hexagons(phases=(0.1, 1.3, 2.0))) != sd.derive_seed(p)


def test_known_answer():
    # Pinned: a change here means every logged signature now names a
    # different seed. Bump the format version instead of updating this.
    assert sd.derive_seed(hexagons()) == KNOWN_SEED
    assert sd.derive_seed(hexagons(), 2) == KNOWN_SEED_2


def test_signature_round_trips_exactly_and_carries_the_seed():
    p = hexagons(sigma_e=0.1 * 0.9)   # 0.09000000000000001: no short decimal form
    sig = sd.signature(p, index=1)
    assert sig["seed"] == sd.derive_seed(p, 1)
    q, index = sd.from_signature(sig)
    assert q == p and index == 1


def test_signature_whose_seed_no_longer_reproduces_is_refused():
    sig = sd.signature(hexagons())
    sig["seed"] ^= 1
    with pytest.raises(ValueError, match="seed"):
        sd.from_signature(sig)


KNOWN_SEED = 1389487983314603801
KNOWN_SEED_2 = 13986849282893592713
