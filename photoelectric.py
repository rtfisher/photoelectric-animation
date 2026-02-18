#!/usr/bin/env python3
"""
Photoelectric Effect — Interactive Animation
=============================================
Top panel:   Cathode-ray tube with light, electrons, and circuit.
Bottom panel: Stopping potential vs. frequency.
Sliders:     Frequency · Intensity · Retarding voltage.

Physics:
  E_photon = h f
  KE_max   = h f − φ        (if h f > φ, else 0)
  V_stop   = KE_max / e     (stopping potential)

Uses φ = 2.0 eV  ⟹  f₀ ≈ 4.83 × 10¹⁴ Hz  (λ₀ ≈ 621 nm, orange-red).
"""

import numpy as np

# ═══════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════
H_PLANCK = 6.626e-34      # Planck constant  [J·s]
E_CHARGE = 1.602e-19      # electron charge  [C]
C_LIGHT  = 3.0e8          # speed of light   [m/s]
PHI_EV   = 2.0            # work function    [eV]
F0       = PHI_EV * E_CHARGE / H_PLANCK   # threshold freq [Hz]

# ═══════════════════════════════════════════════════════════
#  PHYSICS HELPERS
# ═══════════════════════════════════════════════════════════
def ke_max_eV(freq):
    """Maximum kinetic energy of emitted electrons [eV]."""
    return max(H_PLANCK * freq / E_CHARGE - PHI_EV, 0.)


def stopping_potential(freq):
    """Stopping potential [V] (numerically equal to KE_max in eV)."""
    return ke_max_eV(freq)


def photocurrent(freq, intensity, v_applied):
    """Normalised photocurrent (0–1 scale).

    Returns 0 when below threshold or when v_applied ≥ V_stop.
    """
    if freq < F0 * 0.99:
        return 0.
    v_stop = stopping_potential(freq)
    if v_applied >= v_stop - 0.01:
        return 0.
    frac = np.clip(1 - v_applied / v_stop, 0, 1) if v_stop > 0 else 1.
    return float(intensity * frac)


# ═══════════════════════════════════════════════════════════
#  SPECTRUM COLOUR
# ═══════════════════════════════════════════════════════════
def freq_rgb(f):
    """Approximate visible-spectrum RGB for frequency *f* [Hz]."""
    w = C_LIGHT / f * 1e9  # wavelength in nm
    if   w < 380: R, G, B = .40, .00, .60
    elif w < 440: t = (w - 380) / 60;  R, G, B = .40*(1-t), .00, .60+.40*t
    elif w < 490: t = (w - 440) / 50;  R, G, B = .00, t, 1.
    elif w < 510: t = (w - 490) / 20;  R, G, B = .00, 1., 1.-t
    elif w < 580: t = (w - 510) / 70;  R, G, B = t, 1., .00
    elif w < 645: t = (w - 580) / 65;  R, G, B = 1., 1.-t, .00
    elif w < 700:                       R, G, B = 1., .00, .00
    elif w < 780: t = (w - 700) / 80;  R, G, B = 1.-.5*t, .00, .00
    else:                               R, G, B = .50, .00, .00
    return R, G, B

# ═══════════════════════════════════════════════════════════
#  ELECTRON PARTICLE SYSTEM
# ═══════════════════════════════════════════════════════════
CATHODE_X, ANODE_X = 2.5, 8.5
GAP = ANODE_X - CATHODE_X
Y_LO, Y_HI = 1.3, 5.7
VEL_SCALE   = 0.18
ACCEL_SCALE = VEL_SCALE**2 / (2 * GAP)  # ensures V_stop physics


class Electrons:
    """Simple 2-D particle system for photoelectrons."""

    def __init__(self, cap=180):
        self.cap = cap
        self.x  = np.empty(0)
        self.y  = np.empty(0)
        self.vx = np.empty(0)
        self.vy = np.empty(0)

    @property
    def count(self):
        return len(self.x)

    def spawn(self, freq, intensity):
        ke = ke_max_eV(freq)
        if ke <= 0 or self.count >= self.cap:
            return
        rate = intensity * 3
        n = int(rate)
        if np.random.random() < rate - n:
            n += 1
        n = min(n, self.cap - self.count)
        if n <= 0:
            return
        v0  = VEL_SCALE * np.sqrt(ke)
        ang = np.random.normal(0, 0.25, n)
        self.x  = np.append(self.x,  np.full(n, CATHODE_X + 0.12))
        self.y  = np.append(self.y,  np.random.uniform(Y_LO+.4, Y_HI-.4, n))
        self.vx = np.append(self.vx, v0 * np.cos(ang))
        self.vy = np.append(self.vy, v0 * np.sin(ang) * 0.4)

    def step(self, v_applied):
        if self.count == 0:
            return
        self.vx -= ACCEL_SCALE * v_applied
        self.x  += self.vx
        self.y  += self.vy
        # reflect off tube walls
        self.vy[self.y > Y_HI - .2] = -np.abs(self.vy[self.y > Y_HI - .2])
        self.vy[self.y < Y_LO + .2] =  np.abs(self.vy[self.y < Y_LO + .2])
        # remove electrons that exit
        keep = (self.x < ANODE_X) & (self.x > CATHODE_X - .15)
        self.x  = self.x[keep];  self.y  = self.y[keep]
        self.vx = self.vx[keep]; self.vy = self.vy[keep]


# ═══════════════════════════════════════════════════════════
#  GUI  (only when run directly)
# ═══════════════════════════════════════════════════════════
def main():
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Slider

    electrons = Electrons()

    # ── Figure layout ─────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor('#0d0d1a')
    fig.suptitle('Photoelectric Effect Simulation', color='white',
                 fontsize=17, fontweight='bold', y=.98)

    # -- tube panel (top-left) --
    ax_t = fig.add_axes([.04, .42, .57, .52])
    ax_t.set_xlim(-2, 11.5);  ax_t.set_ylim(-.8, 7.8)
    ax_t.set_aspect('equal');  ax_t.axis('off')
    ax_t.set_facecolor('#060610')

    # -- info panel (top-right) --
    ax_i = fig.add_axes([.63, .42, .35, .52])
    ax_i.set_xlim(0, 1);  ax_i.set_ylim(0, 1)
    ax_i.axis('off');  ax_i.set_facecolor('#0d0d1a')

    # -- V_stop plot (bottom-left) --
    ax_p = fig.add_axes([.08, .07, .50, .28])
    ax_p.set_facecolor('#060610')
    ax_p.set_xlabel('Frequency  (\u00d710\u00b9\u2074 Hz)',
                     color='white', fontsize=10)
    ax_p.set_ylabel('Stopping potential  (V)', color='white', fontsize=10)
    ax_p.tick_params(colors='white', labelsize=8)
    for sp in ax_p.spines.values():
        sp.set_color('#333355')
    ax_p.grid(True, color='#1a1a33', lw=.5)

    # theory curve — full line V_stop = (h/e)f − φ/e
    ff = np.linspace(2e14, 12e14, 400)
    ff_above = ff[ff >= F0]
    vs_above = H_PLANCK * ff_above / E_CHARGE - PHI_EV
    ff_below = ff[ff <= F0 * 1.01]
    vs_below = H_PLANCK * ff_below / E_CHARGE - PHI_EV

    # dashed extrapolation below threshold
    ax_p.plot(ff_below / 1e14, vs_below, '--', color='cyan', lw=1.5, alpha=.45)
    # solid line above threshold (physical region)
    ax_p.plot(ff_above / 1e14, vs_above, '-', color='cyan', lw=2,
              label=r'$V_{\rm stop}=\frac{h}{e}\,f - \frac{\phi}{e}$')
    ax_p.axvline(F0 / 1e14, color='#ffcc00', ls='--', lw=1, alpha=.55,
                 label=f'$f_0$ = {F0/1e14:.2f} \u00d710\u00b9\u2074 Hz')
    ax_p.axhline(0, color='#555', ls='-', lw=.5, alpha=.4)
    ax_p.fill_between(ff_above / 1e14, 0, vs_above, color='cyan', alpha=.05)
    # mark −φ/e on y-axis
    ax_p.annotate(r'$-\phi/e$', xy=(2, -PHI_EV),
                  xytext=(3.0, -PHI_EV - .3),
                  color='#ffcc00', fontsize=9,
                  arrowprops=dict(arrowstyle='->', color='#ffcc00', lw=1))
    ax_p.set_xlim(2, 12);  ax_p.set_ylim(-PHI_EV - .5, 5)
    ax_p.legend(fontsize=9, loc='upper left',
                facecolor='#0d0d1a', edgecolor='#555', labelcolor='white')

    # dynamic markers on the plot
    dot,  = ax_p.plot([], [], 'o', ms=11, zorder=5)
    hln,  = ax_p.plot([], [], '--', color='#ff6666', lw=1.2, alpha=.55)
    hlbl  = ax_p.text(11.8, 0, '', color='#ff6666', fontsize=8, va='center')

    # ── Sliders ───────────────────────────────────────────
    skw = dict(facecolor='#14142a')
    axf = fig.add_axes([.70, .30, .24, .025], **skw)
    axi = fig.add_axes([.70, .24, .24, .025], **skw)
    axv = fig.add_axes([.70, .18, .24, .025], **skw)

    sl_freq = Slider(axf, 'f (\u00d710\u00b9\u2074 Hz)', 2, 12, valinit=6,
                     valstep=.1, color='#5577ff')
    sl_int  = Slider(axi, 'Intensity', .1, 1, valinit=.5,
                     valstep=.05, color='#44bb44')
    sl_volt = Slider(axv, 'V_ret (V)', -1, 5, valinit=0,
                     valstep=.1, color='#cc4444')
    for s in (sl_freq, sl_int, sl_volt):
        s.label.set_color('white');  s.valtext.set_color('white')
    fig.text(.70, .34, 'Controls', color='white',
             fontsize=12, fontweight='bold')

    # ── Static tube art ───────────────────────────────────
    ax_t.add_patch(patches.FancyBboxPatch(
        (2, .9), 7, 5.2, boxstyle='round,pad=.35',
        lw=2.5, ec='#3388aa', fc='none'))

    ax_t.add_patch(patches.Rectangle(
        (2.15, 1.2), .35, 4.6, lw=1.2, ec='#8888bb', fc='#3a3a55'))
    ax_t.text(2.32, .45, 'Cathode (\u2212)',
              color='#8899cc', fontsize=8, ha='center')

    ax_t.add_patch(patches.Rectangle(
        (8.40, 1.2), .35, 4.6, lw=1.2, ec='#8888bb', fc='#3a3a55'))
    ax_t.text(8.55, .45, 'Anode (+)',
              color='#8899cc', fontsize=8, ha='center')

    ax_t.plot([2.32, 2.32, 5.0], [1.2, -.1, -.1], color='#666', lw=1.5)
    ax_t.plot([8.57, 8.57, 5.7], [1.2, -.1, -.1], color='#666', lw=1.5)
    ax_t.add_patch(plt.Circle((5.35, -.1), .30,
                   ec='#aaa', fc='#14142a', lw=1.5))
    ax_t.text(5.35, -.1, 'A', color='white', ha='center', va='center',
              fontsize=10, fontweight='bold')

    v_lbl = ax_t.text(5.35, -.6, 'V = 0.0 V', color='#ff9999', fontsize=9,
                       ha='center',
                       bbox=dict(boxstyle='round,pad=.2',
                                 fc='#14142a', ec='#666'))

    ax_t.annotate('', xy=(1.8, 3.5), xytext=(-.5, 3.5),
                  arrowprops=dict(arrowstyle='->', color='#ffcc00', lw=1.5))
    ax_t.text(-1.4, 3.5, r'$h\!f$', color='#ffcc00', fontsize=13,
              ha='center', va='center')

    glow = patches.Ellipse((2.42, 3.5), .22, 4.,
                            fc='yellow', alpha=0, zorder=3)
    ax_t.add_patch(glow)

    # ── Dynamic artists ──────────────────────────────────
    e_scatter = ax_t.scatter([], [], s=14, zorder=10, edgecolors='none')
    rays = [ax_t.plot([], [], lw=2, alpha=.5)[0] for _ in range(7)]
    phase = [0.]

    info_labels = [
        ('Photon frequency',    .92),
        ('Wavelength',          .84),
        ('Photon energy',       .76),
        ('Work function \u03c6', .68),
        ('Max electron KE',    .56),
        ('Stopping potential',  .48),
        ('Applied voltage',     .40),
        ('Photocurrent',        .28),
    ]
    for lab, yy in info_labels:
        ax_i.text(.03, yy, lab, color='#777', fontsize=9, family='monospace')

    vtxt = {}
    val_keys = ['f', 'lam', 'E', 'phi', 'KE', 'Vs', 'Va', 'I']
    val_ypos = [.92, .84, .76, .68, .56, .48, .40, .28]
    for k, yy in zip(val_keys, val_ypos):
        vtxt[k] = ax_i.text(.97, yy, '', color='white', fontsize=10,
                            ha='right', family='monospace', fontweight='bold')

    for yy in (.63, .35):
        ax_i.plot([.03, .97], [yy, yy], color='#333', lw=.5)

    status_txt = ax_i.text(.50, .14, '', color='white', fontsize=12,
                           ha='center', fontweight='bold',
                           bbox=dict(boxstyle='round,pad=.35',
                                     fc='#14142a', ec='#555'))

    # ── Animation ─────────────────────────────────────────
    def animate(_):
        f_hz   = sl_freq.val * 1e14
        inten  = sl_int.val
        v_app  = sl_volt.val

        ke = ke_max_eV(f_hz)
        v_stop = ke
        lam_nm = C_LIGHT / f_hz * 1e9
        e_phot = H_PLANCK * f_hz / E_CHARGE
        rgb    = freq_rgb(f_hz)

        # electrons
        electrons.spawn(f_hz, inten)
        electrons.step(v_app)

        if electrons.count:
            e_scatter.set_offsets(np.c_[electrons.x, electrons.y])
            colors = ['#00ccff' if v > 0 else '#ff7744'
                      for v in electrons.vx]
            e_scatter.set_facecolors(colors)
        else:
            e_scatter.set_offsets(np.empty((0, 2)))

        # light rays
        phase[0] += 0.2
        y_positions = np.linspace(1.8, 5.2, 7)
        for i, ray in enumerate(rays):
            xs = np.linspace(-1.5, 2.15, 55)
            wl_display = .3 + .25 * (lam_nm - 200) / 600
            wave = .12 * inten * np.sin(
                2 * np.pi * xs / wl_display + phase[0] + i * .8)
            ray.set_data(xs, y_positions[i] + wave)
            ray.set_color(rgb)
            ray.set_alpha(.25 + .6 * inten)
            ray.set_linewidth(.8 + 2 * inten)

        # cathode glow
        glow.set_alpha(.15 * inten if f_hz >= F0 * .99 else 0)
        glow.set_facecolor(rgb)

        # info values
        vtxt['f'].set_text(
            f'{f_hz/1e14:.1f} \u00d710\u00b9\u2074 Hz')
        vtxt['f'].set_color(rgb)
        vtxt['lam'].set_text(f'{lam_nm:.0f} nm')
        vtxt['E'].set_text(f'{e_phot:.2f} eV')
        vtxt['phi'].set_text(f'{PHI_EV:.2f} eV')
        vtxt['KE'].set_text(f'{ke:.2f} eV')
        vtxt['KE'].set_color('#44ff44' if ke > 0 else '#ff4444')
        vtxt['Vs'].set_text(f'{v_stop:.2f} V')
        vtxt['Va'].set_text(f'{v_app:.1f} V')

        i_disp = photocurrent(f_hz, inten, v_app)
        if f_hz < F0 * .99:
            stxt = 'BELOW THRESHOLD';           scol = '#ff4444'
        elif v_app >= v_stop - .01:
            stxt = 'CURRENT STOPPED  (V \u2265 V_stop)'; scol = '#ffaa00'
        else:
            stxt = 'CURRENT FLOWING';           scol = '#44ff44'

        vtxt['I'].set_text(f'{i_disp:.2f} a.u.')
        vtxt['I'].set_color('#44ff44' if i_disp > .01 else '#ff4444')
        status_txt.set_text(stxt)
        status_txt.set_color(scol)
        v_lbl.set_text(f'V = {v_app:.1f} V')

        # bottom plot markers
        dot.set_data([f_hz / 1e14], [v_stop])
        dot.set_color(rgb)
        dot.set_markeredgecolor('white')
        dot.set_markeredgewidth(1.5)
        hln.set_data([2, 12], [v_app, v_app])
        hlbl.set_position((11.8, v_app + .15))
        hlbl.set_text(f'V = {v_app:.1f}')

    ani = FuncAnimation(fig, animate, interval=33, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
