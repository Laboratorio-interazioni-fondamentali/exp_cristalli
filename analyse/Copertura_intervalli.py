import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def plot_copertura_relazione(n_min=400, n_max=1800, z=1.0):
    cl_nominale = 2.0 * stats.norm.cdf(z) - 1.0 # 0.6827 per z=1
    eps_grid = np.linspace(0.002, 0.998, 500)
    n_values = np.arange(n_min, n_max + 1) # valori possibili delle doppie
    z2 = z**2

    cov_wald = np.zeros_like(eps_grid)
    cov_wilson = np.zeros_like(eps_grid)

    for n in n_values:
        # 1. Estremi k per Wilson: |k/n - eps| <= z * sqrt(eps*(1-eps)/n)
        half_wil = z * np.sqrt(n * eps_grid * (1.0 - eps_grid))
        k_min_wil = np.ceil(n * eps_grid - half_wil).astype(int)
        k_max_wil = np.floor(n * eps_grid + half_wil).astype(int)

        # 2. Estremi k per Wald (inversione della quadratica in p_hat = k/n)
        denom = 1.0 + z2 / n
        center = (eps_grid + z2 / (2.0 * n)) / denom
        half_w = (z / denom) * np.sqrt((eps_grid * (1.0 - eps_grid) + z2 / (4.0 * n)) / n)
        k_min_w = np.ceil(n * (center - half_w)).astype(int)
        k_max_w = np.floor(n * (center + half_w)).astype(int)

        # Somma esatta tramite CDF binomiale (vettore 1D di 500 elementi invece di matrice 2D)
        cov_wilson += np.where(
            k_max_wil >= k_min_wil,
            stats.binom.cdf(k_max_wil, n, eps_grid) - stats.binom.cdf(k_min_wil - 1, n, eps_grid),
            0.0,
        )
        cov_wald += np.where(
            k_max_w >= k_min_w,
            stats.binom.cdf(k_max_w, n, eps_grid) - stats.binom.cdf(k_min_w - 1, n, eps_grid),
            0.0,
        )

    cov_wald /= len(n_values)
    cov_wilson /= len(n_values)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(eps_grid, cov_wald, color="crimson", lw=1.6, label="Intervallo di Wald")
    ax.plot(eps_grid, cov_wilson, color="royalblue", lw=2.0, label="Intervallo di Wilson")
    ax.axhline(cl_nominale, color="black", ls="--", lw=1.2,
               label=f"CL nominale ($z={z:.0f} \\Rightarrow {cl_nominale*100:.1f}\\%$)")

    ax.set_xlabel(r"Efficienza $\varepsilon$", fontsize=15)
    ax.set_ylabel("Copertura media", fontsize=15)
    ax.set_title(rf"Copertura mediata su $N_{{\mathrm{{doppie}}}} \in [{n_min}, {n_max}]$ ($z = {z:.0f}$)", fontsize=16)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.64, 0.69)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=11)
    plt.tight_layout()
    plt.show()

plot_copertura_relazione(n_min=400, n_max=1800, z=1.0)