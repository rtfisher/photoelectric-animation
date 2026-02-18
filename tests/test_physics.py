"""Tests for the photoelectric-effect physics model.

Covers: constants, KE_max, stopping potential, photocurrent, threshold
behaviour, and the Einstein relation  eV_stop = hf − φ.
"""

import sys, os, math
import numpy as np
import pytest

# Ensure the project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from photoelectric import (
    H_PLANCK, E_CHARGE, C_LIGHT, PHI_EV, F0,
    ke_max_eV, stopping_potential, photocurrent,
)


# ── Constants sanity checks ──────────────────────────────

class TestConstants:
    def test_planck_constant(self):
        assert H_PLANCK == pytest.approx(6.626e-34, rel=1e-3)

    def test_electron_charge(self):
        assert E_CHARGE == pytest.approx(1.602e-19, rel=1e-3)

    def test_speed_of_light(self):
        assert C_LIGHT == pytest.approx(3.0e8, rel=1e-3)

    def test_work_function_positive(self):
        assert PHI_EV > 0

    def test_threshold_frequency(self):
        """f0 = φ / h  (in SI)."""
        expected = PHI_EV * E_CHARGE / H_PLANCK
        assert F0 == pytest.approx(expected, rel=1e-6)

    def test_threshold_frequency_value(self):
        """φ = 2.0 eV → f0 ≈ 4.836 × 10¹⁴ Hz."""
        assert F0 == pytest.approx(4.836e14, rel=1e-2)


# ── KE_max ───────────────────────────────────────────────

class TestKEmax:
    def test_above_threshold(self):
        """KE = hf/e − φ  for f > f0."""
        f = 8e14
        expected = H_PLANCK * f / E_CHARGE - PHI_EV
        assert ke_max_eV(f) == pytest.approx(expected, rel=1e-6)

    def test_below_threshold_is_zero(self):
        assert ke_max_eV(2e14) == 0.

    def test_at_threshold_is_zero(self):
        assert ke_max_eV(F0) == pytest.approx(0., abs=1e-10)

    def test_increases_with_frequency(self):
        assert ke_max_eV(10e14) > ke_max_eV(7e14) > ke_max_eV(5e14)

    def test_never_negative(self):
        for f in np.linspace(1e14, 15e14, 50):
            assert ke_max_eV(f) >= 0.

    @pytest.mark.parametrize("f", [5e14, 6e14, 8e14, 10e14, 12e14])
    def test_einstein_relation(self, f):
        """eV_stop = hf − φ  ⟹  KE_max[eV] = hf/e − φ/e."""
        ke = ke_max_eV(f)
        hf_eV = H_PLANCK * f / E_CHARGE
        assert ke == pytest.approx(max(hf_eV - PHI_EV, 0.), rel=1e-6)


# ── Stopping potential ───────────────────────────────────

class TestStoppingPotential:
    def test_equals_ke_max_in_eV(self):
        """V_stop [V] is numerically equal to KE_max [eV]."""
        for f in [5e14, 7e14, 10e14]:
            assert stopping_potential(f) == ke_max_eV(f)

    def test_zero_below_threshold(self):
        assert stopping_potential(2e14) == 0.

    def test_linear_in_frequency(self):
        """V_stop should grow linearly with f (above threshold).
        Slope = h/e ≈ 4.14 × 10⁻¹⁵ V·s."""
        f1, f2 = 6e14, 10e14
        dV = stopping_potential(f2) - stopping_potential(f1)
        df = f2 - f1
        slope = dV / df
        expected_slope = H_PLANCK / E_CHARGE
        assert slope == pytest.approx(expected_slope, rel=1e-6)

    def test_y_intercept_is_neg_phi(self):
        """Extrapolating to f = 0:  V_stop(0) = −φ/e = −PHI_EV."""
        slope = H_PLANCK / E_CHARGE
        f = 8e14
        intercept = stopping_potential(f) - slope * f
        assert intercept == pytest.approx(-PHI_EV, rel=1e-6)


# ── Photocurrent ─────────────────────────────────────────

class TestPhotocurrent:
    def test_zero_below_threshold(self):
        assert photocurrent(2e14, 1.0, 0.) == 0.

    def test_nonzero_above_threshold(self):
        assert photocurrent(6e14, 0.5, 0.) > 0.

    def test_zero_at_stopping_potential(self):
        f = 8e14
        vs = stopping_potential(f)
        assert photocurrent(f, 1.0, vs) == 0.

    def test_zero_above_stopping_potential(self):
        f = 8e14
        vs = stopping_potential(f)
        assert photocurrent(f, 1.0, vs + 1.0) == 0.

    def test_proportional_to_intensity(self):
        """Doubling intensity doubles current (at fixed f, V)."""
        f, v = 8e14, 0.5
        i1 = photocurrent(f, 0.3, v)
        i2 = photocurrent(f, 0.6, v)
        assert i2 == pytest.approx(2 * i1, rel=1e-6)

    def test_intensity_independent_of_ke(self):
        """KE_max (hence V_stop) does NOT depend on intensity."""
        f = 8e14
        vs1 = stopping_potential(f)  # intensity doesn't appear
        # Current at two intensities both vanish at same V_stop
        assert photocurrent(f, 0.2, vs1) == 0.
        assert photocurrent(f, 1.0, vs1) == 0.

    def test_decreases_with_retarding_voltage(self):
        f = 8e14
        currents = [photocurrent(f, 1.0, v) for v in [0, 0.5, 1.0, 1.5]]
        for a, b in zip(currents, currents[1:]):
            assert a >= b

    def test_saturates_with_accelerating_voltage(self):
        """Negative V (accelerating) should not exceed max current."""
        f = 8e14
        i_zero = photocurrent(f, 1.0, 0.)
        i_neg  = photocurrent(f, 1.0, -1.0)
        assert i_neg == pytest.approx(i_zero, abs=0.01)

    def test_range_zero_to_one(self):
        for f in np.linspace(5e14, 12e14, 10):
            for v in np.linspace(-1, 5, 10):
                I = photocurrent(f, 1.0, v)
                assert 0. <= I <= 1.0 + 1e-9
