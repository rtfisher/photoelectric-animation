# Photoelectric Effect Simulation

Interactive matplotlib animation demonstrating the photoelectric effect for
introductory physics (PHY 213).

![CI](https://github.com/rtfisher/photoelectric-animation/actions/workflows/tests.yml/badge.svg)

## Quick start

```bash
conda run -n npscipy python3 photoelectric.py
```

Or with any Python environment that has **numpy** and **matplotlib** (>= 3.5):

```bash
pip install numpy matplotlib
python photoelectric.py
```

## What it shows

### Top panel — Cathode-ray tube

| Element | Description |
|---------|-------------|
| Coloured waves | Incoming photons; colour and amplitude track frequency and intensity |
| Cyan / orange dots | Electrons moving toward the anode (cyan) or turned back by the retarding field (orange) |
| Cathode glow | Lights up when emission occurs |
| Ammeter (A) | Circuit symbol connecting cathode and anode |
| V label | Displays the applied retarding voltage |

### Right panel — Live readout

Displays photon frequency, wavelength, energy, work function,
max electron KE, stopping potential, applied voltage, and photocurrent
with a colour-coded status indicator:

- **BELOW THRESHOLD** — photon energy < work function
- **CURRENT FLOWING** — electrons reach the anode
- **CURRENT STOPPED** — retarding voltage exceeds stopping potential

### Bottom panel — Stopping potential vs. frequency

- **Solid cyan line** — physical region: V_stop = (h/e) f − φ/e
- **Dashed cyan line** — extrapolation below threshold, reaching −φ/e
- **Yellow dashed vertical** — threshold frequency f₀
- **Coloured dot** — current operating point
- **Red dashed horizontal** — applied retarding voltage

### Controls (sliders)

| Slider | Range | Effect |
|--------|-------|--------|
| **f** (×10¹⁴ Hz) | 2 – 12 | Changes photon energy and colour; below ~4.84 → no emission |
| **Intensity** | 0.1 – 1.0 | Changes number of photons/electrons (not their energy) |
| **V_ret** (V) | −1 – 5 | Retarding potential; at V_stop all current ceases |

## Physics

The simulation implements the Einstein photoelectric equation:

```
KE_max = h f − φ       (if h f > φ, else 0)
V_stop = KE_max / e
```

with work function **φ = 2.0 eV**, giving threshold frequency
**f₀ ≈ 4.84 × 10¹⁴ Hz** (λ₀ ≈ 621 nm, orange-red).

Key behaviours demonstrated:

1. **Frequency dependence** — below f₀ no electrons are emitted regardless
   of intensity. Above f₀, increasing frequency increases electron KE.
2. **Intensity dependence** — more intense light produces more
   photoelectrons (higher current) but does **not** change their maximum
   kinetic energy.
3. **Stopping potential** — a retarding voltage V_stop = KE_max/e is
   sufficient to halt all photocurrent.

## Tests

The test suite validates both the physics model and the visualisation layer.

```bash
# Run with conda
conda run -n npscipy pytest tests/ -v

# Or with pip-installed pytest
pytest tests/ -v
```

### Test modules

| Module | What it covers |
|--------|---------------|
| `test_physics.py` | Constants, KE_max, stopping potential, photocurrent, Einstein relation, linearity of V_stop(f) |
| `test_spectrum.py` | freq → RGB mapping: range, dominant channels, continuity |
| `test_electrons.py` | Particle spawning, boundary removal, retarding-field deceleration, V_stop scaling |
| `test_visualization.py` | Figure construction, slider ranges, theory curve data, single-frame rendering |

### CI

GitHub Actions runs the full suite on **Ubuntu + macOS** with
**Python 3.10 / 3.11 / 3.12** on every push and PR.
See `.github/workflows/tests.yml`.

## Project structure

```
photoelectric.py          Main script (physics + GUI)
tests/
  test_physics.py         Physics model tests
  test_spectrum.py        Colour-mapping tests
  test_electrons.py       Particle-system tests
  test_visualization.py   Rendering / figure tests
.github/workflows/
  tests.yml               CI pipeline
README.md                 This file
```

## Requirements

- Python >= 3.10
- NumPy
- Matplotlib >= 3.5
