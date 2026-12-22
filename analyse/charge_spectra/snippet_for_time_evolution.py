import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

FILE_CSV = "piombo_u_c_c1c5_d_bar_damped.csv"
CH_ALL = ["ch_2", "ch_3", "ch_4", "ch_6", "ch_7", "ch_8", "ch_9", "ch_10", "ch_11", "ch_12"]
I_MIN, I_MAX = 4000, 12000

# Stile pulito e leggibile per inserimento in LaTeX
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

dat = pd.read_csv(FILE_CSV)[CH_ALL].dropna().reset_index(drop=True)
idx = dat.index.to_numpy()

# ==============================================================================
# 1) EVOLUZIONE TEMPORALE DEI PIEDISTALLI (3x2: diretto a sx, attenuato a dx)
# ==============================================================================
coppie = [
    ("ch_10", "ch_10 (c4 — diretto)",   "ch_4", "ch_4 (c4 — attenuato)"),
    ("ch_12", "ch_12 (c6 — diretto)",   "ch_6", "ch_6 (c6 — attenuato)"),
    ("ch_8",  "ch_8 (c2 — diretto)",    "ch_2", "ch_2 (c2 — attenuato)"),
]

fig, axes = plt.subplots(3, 2, figsize=(11.0, 8.2), sharex=True)

for r, (c_dir, tit_dir, c_att, tit_att) in enumerate(coppie):
    for c_idx, (ch, titolo, is_att) in enumerate([(c_dir, tit_dir, False), (c_att, tit_att, True)]):
        ax = axes[r, c_idx]
        y = dat[ch].to_numpy()
        roll_med = dat[ch].rolling(250, center=True, min_periods=50).median()

        ax.axvspan(I_MIN, I_MAX, color="#2ca02c", alpha=0.10, zorder=0)
        ax.plot(idx, y, ".", ms=1.3, alpha=0.18, color="#1f77b4", rasterized=True, zorder=1)
        ax.plot(idx, roll_med, color="#d62728", lw=1.9, zorder=3)
        ax.axvline(I_MIN, color="#2ca02c", ls="--", lw=1.3, zorder=2)
        ax.axvline(I_MAX, color="#2ca02c", ls="--", lw=1.3, zorder=2)

        # Limiti y centrati sulla banda del piedistallo (evita di schiacciare il drift)
        pad_low, pad_high = (2.8, 4.8) if is_att else (5.5, 10.0)
        ax.set_ylim(roll_med.min() - pad_low, roll_med.max() + pad_high)
        ax.set_xlim(0, len(dat))
        ax.set_title(titolo, fontweight="bold", pad=6)
        ax.grid(True, alpha=0.25, ls=":")

        if c_idx == 0:
            ax.set_ylabel("Conteggio ADC grezzo")
        if r == len(coppie) - 1:
            ax.set_xlabel("Indice evento")

handles = [
    Line2D([0], [0], marker=".", color="none", markerfacecolor="#1f77b4",
           markersize=9, label="Eventi grezzi"),
    Line2D([0], [0], color="#d62728", lw=2.0, label="Mediana mobile (250 eventi)"),
    Patch(facecolor="#2ca02c", edgecolor="#2ca02c", ls="--", alpha=0.22,
          label=f"Finestra quasi-stazionaria [{I_MIN}, {I_MAX}]"),
]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True,
           framealpha=0.95, bbox_to_anchor=(0.5, 0.995))

fig.tight_layout(rect=[0, 0, 1, 0.945])
fig.savefig("evoluzione_temporale_piedistalli.png", dpi=300, bbox_inches="tight")
print("Salvata: evoluzione_temporale_piedistalli.png")

# ==============================================================================
# 2) CORRELAZIONE ch_12 vs ch_6 (RAMO FISICO vs RAMO SPURIO)
# ==============================================================================
stab = dat.iloc[I_MIN:I_MAX]
x0 = stab["ch_6"].median()
y0 = stab["ch_12"].median()

fig2, ax2 = plt.subplots(figsize=(6.4, 4.8))
ax2.scatter(dat["ch_6"], dat["ch_12"], s=10, alpha=0.35, color="#1f77b4",
            edgecolors="none", rasterized=True, label="Eventi run con piombo")

xx = np.linspace(x0, x0 + 25, 200)
ax2.plot(xx, y0 + 12.59 * (xx - x0), color="#222222", ls="--", lw=1.6,
         label="Attenuazione nominale ($m = 12.59$)")
ax2.plot(xx, y0 + 11.10 * (xx - x0), color="#d62728", ls="-", lw=1.8,
         label="Pendenza calibrata c6 ($m = 11.10$)")

# Evidenzia il ramo spurio osservato a ch_6 ~ x0 + [13..23] con ch_12 basso
box = Rectangle((x0 + 12.5, y0 + 5), 11.5, 62, facecolor="#ff7f0e", alpha=0.14,
                edgecolor="#d95f02", ls="--", lw=1.5, label="Popolazione spuria su ch_6")
ax2.add_patch(box)

ax2.set_xlim(x0 - 4, x0 + 28)
ax2.set_ylim(y0 - 10, y0 + 240)
ax2.set_title("Cristallo 6 (c6): ch_12 vs ch_6 nel run con piombo", fontweight="bold", pad=8)
ax2.set_xlabel("Conteggio grezzo canale attenuato ch_6 [ADC]")
ax2.set_ylabel("Conteggio grezzo canale diretto ch_12 [ADC]")
ax2.grid(True, alpha=0.3, ls=":")

leg2 = ax2.legend(loc="upper left", frameon=True, framealpha=0.94, markerscale=1.8)
h2 = getattr(leg2, "legend_handles", getattr(leg2, "legendHandles", []))
if h2:
    h2[0].set_alpha(1.0)

fig2.tight_layout()
fig2.savefig("correlazione_ch12_ch6_piombo.png", dpi=300, bbox_inches="tight")
print("Salvata: correlazione_ch12_ch6_piombo.png")

plt.show()