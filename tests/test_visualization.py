"""Tests for the matplotlib visualization layer.

Uses the non-interactive Agg backend so tests run headlessly in CI.
"""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Slider

from photoelectric import (
    H_PLANCK, E_CHARGE, PHI_EV, F0, C_LIGHT,
    ke_max_eV, stopping_potential, freq_rgb, Electrons,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


# ── Theory curve data ────────────────────────────────────

class TestTheoryCurve:
    """Verify the data that would be plotted on the V_stop-vs-f axes."""

    def test_above_threshold_matches_formula(self):
        ff = np.linspace(F0, 12e14, 200)
        for f in ff:
            expected = H_PLANCK * f / E_CHARGE - PHI_EV
            assert stopping_potential(f) == pytest.approx(expected, rel=1e-6)

    def test_below_threshold_is_zero(self):
        ff = np.linspace(1e14, F0 * 0.98, 100)
        for f in ff:
            assert stopping_potential(f) == 0.

    def test_dashed_line_extends_negative(self):
        """The extrapolated line below f0 should go below zero."""
        f_low = 2e14
        v_extrap = H_PLANCK * f_low / E_CHARGE - PHI_EV
        assert v_extrap < 0

    def test_y_intercept_at_f0(self):
        """V_stop(f0) = 0 by definition."""
        assert stopping_potential(F0) == pytest.approx(0., abs=1e-10)


# ── Figure construction smoke test ───────────────────────

class TestFigureCreation:
    """Ensure the main() figure can be built without errors."""

    def _build_figure(self):
        """Build the figure from main() logic (sans plt.show)."""
        fig = plt.figure(figsize=(14, 9))
        ax_t = fig.add_axes([.04, .42, .57, .52])
        ax_i = fig.add_axes([.63, .42, .35, .52])
        ax_p = fig.add_axes([.08, .07, .50, .28])
        axf  = fig.add_axes([.70, .30, .24, .025])
        axi  = fig.add_axes([.70, .24, .24, .025])
        axv  = fig.add_axes([.70, .18, .24, .025])
        sl_f = Slider(axf, 'f', 2, 12, valinit=6)
        sl_i = Slider(axi, 'I', .1, 1,  valinit=.5)
        sl_v = Slider(axv, 'V', -1, 5,  valinit=0)
        return fig, (ax_t, ax_i, ax_p), (sl_f, sl_i, sl_v)

    def test_figure_has_correct_axes_count(self):
        fig, axes, sliders = self._build_figure()
        # 3 content + 3 slider = 6
        assert len(fig.axes) == 6

    def test_slider_ranges(self):
        _, _, (sf, si, sv) = self._build_figure()
        assert sf.valmin == 2 and sf.valmax == 12
        assert si.valmin == pytest.approx(.1) and si.valmax == 1
        assert sv.valmin == -1 and sv.valmax == 5

    def test_slider_initial_values(self):
        _, _, (sf, si, sv) = self._build_figure()
        assert sf.val == pytest.approx(6)
        assert si.val == pytest.approx(.5)
        assert sv.val == pytest.approx(0)

    def test_static_patches_can_be_added(self):
        fig, (ax_t, _, _), _ = self._build_figure()
        ax_t.add_patch(patches.FancyBboxPatch(
            (2, .9), 7, 5.2, boxstyle='round,pad=.35'))
        ax_t.add_patch(patches.Rectangle((2.15, 1.2), .35, 4.6))
        assert len(ax_t.patches) >= 2


# ── Animation frame smoke test ───────────────────────────

class TestAnimationFrame:
    """Run one frame of the animation logic and check outputs."""

    def test_single_frame_runs(self):
        """Build key artists, run one physics step, update them."""
        fig, ax = plt.subplots()
        electrons = Electrons(cap=50)

        f_hz  = 8e14
        inten = 0.7
        v_app = 0.5

        electrons.spawn(f_hz, inten)
        electrons.step(v_app)

        ke = ke_max_eV(f_hz)
        v_stop = ke
        rgb = freq_rgb(f_hz)

        # Scatter update
        scat = ax.scatter([], [], s=14)
        if electrons.count:
            scat.set_offsets(np.c_[electrons.x, electrons.y])

        # Plot marker update
        dot, = ax.plot([], [], 'o')
        dot.set_data([f_hz / 1e14], [v_stop])
        dot.set_color(rgb)

        fig.canvas.draw()  # force render — should not raise

    def test_multiple_frames_no_crash(self):
        electrons = Electrons(cap=50)
        for _ in range(100):
            electrons.spawn(8e14, 0.5)
            electrons.step(0.3)
        # Just checking it doesn't raise
        assert electrons.count >= 0

    def test_below_threshold_frame(self):
        """Frame with f < f0 should produce zero electrons."""
        electrons = Electrons(cap=50)
        electrons.spawn(2e14, 1.0)
        electrons.step(0.)
        assert electrons.count == 0

    def test_frame_output_image(self, tmp_path):
        """Render a frame to a PNG file — verifies no rendering errors."""
        fig, ax = plt.subplots()
        ff = np.linspace(2e14, 12e14, 200)
        vs = np.maximum(H_PLANCK * ff / E_CHARGE - PHI_EV, 0)
        ax.plot(ff / 1e14, vs)
        ax.set_xlim(2, 12)
        out = tmp_path / "frame.png"
        fig.savefig(str(out), dpi=50)
        assert out.stat().st_size > 0
