"""Tests for the Electrons particle-system simulation."""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from photoelectric import (
    Electrons, ke_max_eV, F0, PHI_EV,
    CATHODE_X, ANODE_X, GAP, VEL_SCALE, ACCEL_SCALE,
    Y_LO, Y_HI,
)


@pytest.fixture
def fresh():
    """Return a fresh Electrons instance."""
    return Electrons(cap=100)


class TestSpawn:
    def test_no_spawn_below_threshold(self, fresh):
        fresh.spawn(2e14, 1.0)
        assert fresh.count == 0

    def test_spawn_above_threshold(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        assert fresh.count > 0

    def test_spawn_at_cathode(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        assert np.all(fresh.x >= CATHODE_X)

    def test_electrons_inside_tube_vertically(self, fresh):
        np.random.seed(42)
        for _ in range(20):
            fresh.spawn(8e14, 1.0)
        assert np.all(fresh.y > Y_LO)
        assert np.all(fresh.y < Y_HI)

    def test_initial_vx_positive(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        # Most electrons should head toward the anode
        assert np.mean(fresh.vx > 0) > 0.9

    def test_higher_intensity_more_electrons(self):
        np.random.seed(0)
        e_low = Electrons(cap=500)
        e_hi  = Electrons(cap=500)
        for _ in range(50):
            e_low.spawn(8e14, 0.2)
            e_hi.spawn(8e14, 1.0)
        assert e_hi.count > e_low.count

    def test_cap_respected(self):
        e = Electrons(cap=10)
        np.random.seed(0)
        for _ in range(100):
            e.spawn(8e14, 1.0)
        assert e.count <= 10

    def test_velocity_scales_with_sqrt_ke(self):
        """v0 = VEL_SCALE * sqrt(KE).  Higher freq → faster electrons."""
        np.random.seed(42)
        e1 = Electrons(); e1.spawn(6e14, 1.0)
        np.random.seed(42)
        e2 = Electrons(); e2.spawn(10e14, 1.0)
        if e1.count > 0 and e2.count > 0:
            assert np.mean(np.abs(e2.vx)) > np.mean(np.abs(e1.vx))


class TestStep:
    def test_electrons_move_forward_no_field(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        x0 = fresh.x.copy()
        fresh.step(0.)
        assert np.all(fresh.x > x0[:fresh.count])

    def test_retarding_field_decelerates(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 0.5)
        vx_before = fresh.vx.copy()
        fresh.step(2.0)
        # vx should decrease
        assert np.all(fresh.vx < vx_before[:fresh.count])

    def test_electrons_removed_at_anode(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        # Step many times with no field → electrons reach the anode
        for _ in range(200):
            fresh.step(0.)
        assert fresh.count == 0

    def test_electrons_removed_when_returned(self, fresh):
        np.random.seed(42)
        fresh.spawn(8e14, 1.0)
        # Apply huge retarding voltage to push all electrons back
        for _ in range(200):
            fresh.step(20.)
        assert fresh.count == 0

    def test_vertical_containment(self, fresh):
        """Electrons should bounce off the tube walls, not escape."""
        np.random.seed(42)
        for _ in range(10):
            fresh.spawn(8e14, 1.0)
        for _ in range(50):
            fresh.step(0.)
            if fresh.count > 0:
                assert np.all(fresh.y > Y_LO - 0.5)
                assert np.all(fresh.y < Y_HI + 0.5)

    def test_step_on_empty_system(self, fresh):
        """Stepping with no electrons should not raise."""
        fresh.step(0.)
        fresh.step(5.)
        assert fresh.count == 0


class TestStoppingPotentialPhysics:
    """Verify that V_stop in the simulation matches the theory.

    An electron emitted with KE_max should just barely reach the anode
    when V_applied = V_stop.  The simulation scales are chosen so that
    v0² / (2a) = GAP  when V = V_stop.
    """

    def test_scale_relation(self):
        """ACCEL_SCALE = VEL_SCALE² / (2 · GAP)."""
        assert ACCEL_SCALE == pytest.approx(
            VEL_SCALE**2 / (2 * GAP), rel=1e-10)

    @pytest.mark.parametrize("f", [6e14, 8e14, 10e14])
    def test_range_equals_gap_at_vstop(self, f):
        """v0²/(2a) = GAP  when V = V_stop = KE_max_eV."""
        ke = ke_max_eV(f)
        if ke <= 0:
            pytest.skip("below threshold")
        v0 = VEL_SCALE * np.sqrt(ke)
        a  = ACCEL_SCALE * ke            # V_stop = ke for this φ
        rng = v0**2 / (2 * a)
        assert rng == pytest.approx(GAP, rel=1e-10)
