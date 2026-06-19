import numpy as np
import matplotlib.pyplot as plt

r, x, warmup, N, bins = 3.9999, 0.1, 500, 50000, 50

for _ in range(warmup):
    x = r * x * (1 - x)

states = []
for _ in range(N):
    x = r * x * (1 - x)
    states.append(x)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(states, bins=bins, density=True, alpha=0.6,
        color='steelblue', label=r'Histogram of $x_n$')

xvals = np.linspace(0.005, 0.995, 500)
rho = 1 / (np.pi * np.sqrt(xvals * (1 - xvals)))
ax.plot(xvals, rho, 'r-', linewidth=2,
        label=r'$\rho(x) = \frac{1}{\pi\sqrt{x(1-x)}}$')

ax.set_xlabel(r'$x_n$', fontsize=11)
ax.set_ylabel('Probability density', fontsize=11)
ax.set_ylim(0, 8)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('fig2_arcsine.pdf', dpi=300)  # PDF untuk IEEE
plt.show()