import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── parameters ────────────────────────────────────────────────────────────────
r   = 3.9999
N   = 80
x_a = 0.1
x_b = 0.1 + 1e-12

# ── simulate ──────────────────────────────────────────────────────────────────
orbit_a, orbit_b, diff = [x_a], [x_b], [abs(x_a - x_b)]

for _ in range(N):
    x_a = r * x_a * (1 - x_a)
    x_b = r * x_b * (1 - x_b)
    orbit_a.append(x_a)
    orbit_b.append(x_b)
    diff.append(max(abs(x_a - x_b), 1e-15))   # floor for log scale

iters = np.arange(N + 1)

# ── figure setup ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(6.5, 5.5))
gs  = gridspec.GridSpec(2, 1, hspace=0.42, height_ratios=[1, 0.75])

BLUE  = '#378ADD'
RED   = '#E24B4A'
AMBER = '#BA7517'
GRAY  = '#888780'

# ── panel 1: raw trajectories ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0])

ax1.plot(iters, orbit_a, color=BLUE,  lw=1.8, label=r'$x_0 = 0.1$')
ax1.plot(iters, orbit_b, color=RED,   lw=1.8, ls='--',
         label=r'$x_0 = 0.1 + 10^{-12}$')
ax1.axvline(40, color=GRAY, lw=1.2, ls=':', alpha=0.8)
ax1.text(41, 0.93, 'divergence\n~$n=40$', fontsize=8,
         color=GRAY, va='top')

ax1.set_xlim(0, N)
ax1.set_ylim(-0.02, 1.05)
ax1.set_xlabel('Iteration $n$', fontsize=10)
ax1.set_ylabel('$x_n$', fontsize=10)
ax1.legend(fontsize=8.5, loc='upper left', framealpha=0.7)
ax1.tick_params(labelsize=9)
ax1.spines[['top', 'right']].set_visible(False)

# ── panel 2: |Δx_n| on log scale ─────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1])

ax2.semilogy(iters, diff, color=AMBER, lw=1.8)
ax2.fill_between(iters, 1e-15, diff,
                 color=AMBER, alpha=0.12)

# annotate Lyapunov slope on the linear-growth segment (n=5..38)
seg  = slice(5, 38)
poly = np.polyfit(iters[seg], np.log(diff)[seg], 1)
slope = poly[0]
ax2.text(5, 1e-9,
         rf'slope $\approx$ {slope:.3f} $\approx$ ln 2 $\approx$ $\lambda$',
         fontsize=8, color=AMBER)

ax2.axvline(40, color=GRAY, lw=1.2, ls=':', alpha=0.8)
ax2.set_xlim(0, N)
ax2.set_ylim(1e-14, 5)
ax2.set_xlabel('Iteration $n$', fontsize=10)
ax2.set_ylabel(r'$|x_n^{(a)} - x_n^{(b)}|$', fontsize=10)
ax2.tick_params(labelsize=9)
ax2.spines[['top', 'right']].set_visible(False)

# ── caption ───────────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.01,
    r'Fig. 3.  Exponential divergence of two Logistic Map trajectories'
    '\n'
    r'with $\Delta x_0 = 10^{-12}$, demonstrating sensitivity to initial conditions.',
    ha='center', fontsize=8.5, style='italic', color='#444441'
)

plt.savefig('fig3_trajectory_divergence.pdf',
            dpi=300, bbox_inches='tight', format='pdf')
plt.savefig('fig3_trajectory_divergence.png',
            dpi=300, bbox_inches='tight')
print('Saved: fig3_trajectory_divergence.pdf  &  .png')
plt.show()