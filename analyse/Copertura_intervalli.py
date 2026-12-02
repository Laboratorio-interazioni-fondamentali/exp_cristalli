import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def plot_copertura_relazione(n_min=60, n_max=110, z=1.0):
    cl_nominale = 2.0 * stats.norm.cdf(z) - 1.0  # ~ 0.6827 per z = 1
    eps_grid = np.linspace(0.002, 0.998, 500)
    n_values = np.arange(n_min, n_max + 1) # valori possibili delle doppie

    cov_wald = np.zeros_like(eps_grid)
    cov_wilson = np.zeros_like(eps_grid)

    for n in n_values:
        k = np.arange(n + 1, dtype=float)
        p_hat = k / n # stima puntuale dell'efficienza per ogni possibile valore di n

        # 1. Intervallo di Wald
        err_w = z * np.sqrt(p_hat * (1.0 - p_hat) / n) # si annulla per valori di efficienza pari a 0 e 1
        w_low = np.clip(p_hat - err_w, 0.0, 1.0) # taglia eventuali valori fuori dall'intevrallo [0, 1]
        w_high = np.clip(p_hat + err_w, 0.0, 1.0)

        # 2. Intervallo di Wilson
        z2 = z**2
        denom = 1.0 + z2 / n
        center = (p_hat + z2 / (2.0 * n)) / denom
        half = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
        wil_low = np.clip(center - half, 0.0, 1.0)
        wil_high = np.clip(center + half, 0.0, 1.0)

        # Matrice Probabilità binomiale P(K = k | n, eps) di avere k_j triple data efficienza_i: di dim 500 x (n+1)
        pmf = stats.binom.pmf(k[None, :], n, eps_grid[:, None])

        cov_wald += np.sum(pmf * ((eps_grid[:, None] >= w_low) & (eps_grid[:, None] <= w_high)), axis=1)
        cov_wilson += np.sum(pmf * ((eps_grid[:, None] >= wil_low) & (eps_grid[:, None] <= wil_high)), axis=1)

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
    ax.set_ylim(0.1, 0.90)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=11)
    plt.tight_layout()
    plt.show()

plot_copertura_relazione(n_min=60, n_max=110, z=1.0)
