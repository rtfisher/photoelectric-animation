"""Tests for the frequency-to-RGB spectrum colour mapping."""

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from photoelectric import freq_rgb, C_LIGHT


def _wavelength(f):
    return C_LIGHT / f * 1e9


class TestFreqRGB:
    """Verify freq_rgb returns sensible colours across the spectrum."""

    @pytest.mark.parametrize("f", np.linspace(2e14, 15e14, 30))
    def test_returns_3_tuple(self, f):
        rgb = freq_rgb(f)
        assert isinstance(rgb, tuple)
        assert len(rgb) == 3

    @pytest.mark.parametrize("f", np.linspace(2e14, 15e14, 30))
    def test_channels_in_range(self, f):
        for ch in freq_rgb(f):
            assert 0. <= ch <= 1.0

    def test_red_light_is_red_dominant(self):
        """~650 nm → red channel should be largest."""
        f = C_LIGHT / 650e-9
        R, G, B = freq_rgb(f)
        assert R > G and R > B

    def test_green_light_is_green_dominant(self):
        """~530 nm → green channel should be largest."""
        f = C_LIGHT / 530e-9
        R, G, B = freq_rgb(f)
        assert G >= R and G >= B

    def test_blue_light_is_blue_dominant(self):
        """~460 nm → blue channel should be largest."""
        f = C_LIGHT / 460e-9
        R, G, B = freq_rgb(f)
        assert B > R and B > G

    def test_uv_has_violet_hue(self):
        """UV (λ < 380 nm) should have nonzero R and B."""
        f = C_LIGHT / 300e-9
        R, G, B = freq_rgb(f)
        assert R > 0 and B > 0

    def test_ir_has_red_hue(self):
        """IR (λ > 780 nm) should have nonzero R only."""
        f = C_LIGHT / 900e-9
        R, G, B = freq_rgb(f)
        assert R > 0 and G == 0 and B == 0

    def test_continuity_across_boundaries(self):
        """No large jumps in colour between adjacent frequencies."""
        freqs = np.linspace(3e14, 10e14, 200)
        rgbs = [freq_rgb(f) for f in freqs]
        for i in range(1, len(rgbs)):
            for ch in range(3):
                diff = abs(rgbs[i][ch] - rgbs[i-1][ch])
                assert diff < 0.20, (
                    f"Jump of {diff:.3f} in channel {ch} near "
                    f"f={freqs[i]:.2e} Hz ({_wavelength(freqs[i]):.0f} nm)")
