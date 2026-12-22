import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# --- 1. LETTURA DATI E CONFIGURAZIONE ---
df = pd.read_csv("sciami_damped.csv")
ore = (df["time_s"] - df["time_s"].min()) / 3600.0

ATTIVI = {
    "c1": ("ch_7",  "ch_1", 1.000),
    "c3": ("ch_9",  "ch_3", 0.414),
    "c4": ("ch_10", "ch_4", 0.834),
    "c5": ("ch_11", "ch_5", 0.518),
}
SPENTI = ["ch_2", "ch_6", "ch_8", "ch_12"]
N_SIGMA = 5.0                           # soglia di hit = N_SIGMA * sigma_ped

def piedistallo_locale(serie, tol, w=25):
    v = serie.to_numpy()
    return np.array([
        np.median(x[np.abs(x - np.percentile(x, 25)) <= tol])
        for x in (v[max(0, i - w):i + w + 1] for i in range(len(v)))
    ])

salto_comune = (df[SPENTI] - df[SPENTI].rolling(51, center=True, min_periods=15).median()).median(axis=1)
corr_salto = np.where(salto_comune > 5, salto_comune, 0)

# --- 2. PIEDISTALLO, SIGMA_PED, SOGLIE E RICOSTRUZIONE CARICA ---
ped_dir, q_dir, q_att = {}, {}, {}
sigma_ped, soglia_adc, pendenze = {}, {}, {}
q_ricostruita, q_eq, overflow = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

for nome, (d, a, feq) in ATTIVI.items():
    ped_dir[nome] = piedistallo_locale(df[d], tol=3.5)
    ped_att       = piedistallo_locale(df[a], tol=2.0)

    qd = df[d] - ped_dir[nome] - corr_salto
    qa = df[a] - ped_att       - corr_salto
    q_dir[nome], q_att[nome] = qd, qa

    # sigma_ped dal semilato sinistro Q <= 0 (privo di segnale fisico)
    q_neg = qd[qd < 0]
    n_zero = (qd == 0).sum()
    sig = np.sqrt(np.sum(q_neg**2) / (len(q_neg) + 0.5 * n_zero))
    sigma_ped[nome] = sig
    soglia_adc[nome] = N_SIGMA * sig

    # Overflow canale diretto (collassa a ~108-111 ADC) -> ricostruzione dal ramo attenuato
    ov = ((qa > 50) & (df[d] < 150)) | (df[d] >= 950)
    overflow[nome] = ov

    zona_lin = (~ov) & (qa >= 4) & (qd >= 35) & (salto_comune <= 5)
    m, _ = np.polyfit(qa[zona_lin], qd[zona_lin], 1)
    pendenze[nome] = (m, qa[zona_lin].corr(qd[zona_lin]))

    q_ricostruita[nome] = np.where(ov, m * qa, qd)
    q_eq[nome]          = q_ricostruita[nome] * feq

# --- 3. HIT (Q > 5 * sigma_ped), CRISTALLI ACCESI E CARICA TOTALE ---
hit = pd.DataFrame({k: q_ricostruita[k] > soglia_adc[k] for k in ATTIVI})
n_accesi = hit.sum(axis=1)
q_tot = q_eq.sum(axis=1)
N = len(df)

# --- 4. STAMPA RISULTATI ---
print(f"=== TRIGGER ESTERNO SCIAMI ({N} eventi in {ore.max():.1f} ore, tasso {N/(ore.max()*3.6):.2f} mHz) ===")
print(f"Criterio soglia: Q > {N_SIGMA:.0f} * sigma_ped (sigma_ped stimata dal semilato sinistro Q <= 0)")
print(f"Eventi con almeno un canale diretto in overflow: {overflow.any(axis=1).sum()} ({100*overflow.any(axis=1).mean():.1f}%)\n")

tab = pd.DataFrame({
    "sigma_ped [ADC]":  {k: round(sigma_ped[k], 2) for k in ATTIVI},
    "Soglia [ADC]":     {k: round(soglia_adc[k], 1) for k in ATTIVI},
    "Soglia [ADC eq.]": {k: round(soglia_adc[k] * ATTIVI[k][2], 1) for k in ATTIVI},
    "Hit":              hit.sum(),
    "Hit [%]":          (100 * hit.mean()).round(1),
    "Overflow":         overflow.sum(),
    "Deriva [ADC]":     {k: round(ped_dir[k].max() - ped_dir[k].min(), 1) for k in ATTIVI},
    "Pendenza m":       {k: round(pendenze[k][0], 2) for k in ATTIVI},
    "Linearita r":      {k: round(pendenze[k][1], 4) for k in ATTIVI},
})
print("--- Riepilogo per cristallo ---")
print(tab.to_string())

print("\n--- Cristalli accesi per evento (su 4 attivi) ---")
for k in range(5):
    cnt = (n_accesi == k).sum()
    print(f"  {k} cristalli accesi : {cnt:3d} eventi ({100*cnt/N:5.1f}%)")
print(f"  Almeno 1 acceso    : {(n_accesi >= 1).sum():3d} eventi ({100*(n_accesi >= 1).mean():5.1f}%)")

print("\n--- Carica totale ricostruita Q_tot (4 cristalli) ---")
n_con_hit = (n_accesi >= 1).sum()
for soglia in (220, 400, 1000):
    cnt = (q_tot > soglia).sum()
    print(f"  Q_tot > {soglia:4d} ADC eq. ({soglia/53.4:4.1f} MIP): {cnt:2d} eventi ({100*cnt/N:4.1f}% tot | {100*cnt/n_con_hit:4.1f}% con >=1 hit)")
print(f"  Massimo osservato  : {q_tot.max():.0f} ADC eq. ({q_tot.max()/53.4:.1f} MIP)")

print("\n--- Correlazione tra le cariche ricostruite ---")
print(q_eq.corr().round(2))

# --- 5. GRAFICO 1: DERIVA PIEDISTALLI + SOGLIA (+5 sigma_ped) ---
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11})

fig1, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True)
for ax, (nome, (d, _, _)) in zip(axes.flat, ATTIVI.items()):
    p, s = ped_dir[nome], soglia_adc[nome]
    ax.plot(ore, df[d], ".", ms=4.5, alpha=0.55, color="#1f77b4", label="Eventi grezzi")
    ax.plot(ore, p, color="#d62728", lw=2.0, label="Piedistallo locale")
    ax.plot(ore, p + s, color="#2ca02c", ls="--", lw=1.7, label=r"Soglia ($+5\,\sigma_{\mathrm{ped}}$)")
    ax.set_ylim(p.min() - 4, p.max() + 18)
    ax.set_title(f"{nome} ({d}) — deriva {p.max()-p.min():.1f} ADC, soglia +{s:.1f} ADC", fontweight="bold")
    ax.grid(True, alpha=0.3, ls=":")
    if nome in ("c1", "c4"):
        ax.set_ylabel("Conteggio ADC grezzo")
    if nome in ("c4", "c5"):
        ax.set_xlabel("Tempo trascorso [ore]")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig1.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))
fig1.tight_layout(rect=[0, 0, 1, 0.93])
fig1.savefig("sciami_deriva_piedistalli.png", dpi=300, bbox_inches="tight")

# --- 6. GRAFICO 2: SPETTRO CARICA TOTALE + OVERFLOW SU c1 ---
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

bins = np.logspace(np.log10(3), np.log10(15000), 23)
ax1.hist(q_tot[(n_accesi >= 1) & (q_tot > 0)], bins=bins, color="#5b84b1", alpha=0.45,
         edgecolor="#2c4a70", lw=1.1, label=f"Almeno 1 cristallo acceso ({(n_accesi>=1).sum()} ev.)")
ax1.hist(q_tot[(n_accesi == 4) & (q_tot > 0)], bins=bins, color="#d95f02", alpha=0.80,
         edgecolor="#7a3200", lw=1.1, label=f"Tutti e 4 i cristalli accesi ({(n_accesi==4).sum()} ev.)")
ax1.axvline(220, color="#222222", ls="--", lw=1.4, label="Soglia 220 ADC eq. (~4.1 MIP)")
ax1.set_xscale("log")
ax1.set_xlim(3, 15000)
ax1.set_ylim(0, 18)
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
ax1.set_xlabel(r"Carica totale ricostruita $Q_{\mathrm{tot}}$ [ADC eq.]")
ax1.set_ylabel("Numero di eventi per bin")
ax1.grid(True, which="major", alpha=0.3, ls=":")
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.5)
ax1.secondary_xaxis("top", functions=(lambda x: x / 53.4, lambda x: x * 53.4)).set_xlabel(
    r"Equivalente [MIP] ($\mu_1 = 53.4$ ADC)", labelpad=5
)
ax1.set_title("(a) Spettro di carica totale (4 cristalli)", fontweight="bold", pad=12, y=1.18)

ov1 = overflow["c1"] & (df["ch_7"] < 200)
ok1 = (~ov1) & (salto_comune <= 5)
ax2.scatter(q_att["c1"][ok1], q_dir["c1"][ok1], s=24, color="#1f77b4", alpha=0.8, label="Regime lineare")
ax2.scatter(q_att["c1"][ov1], q_dir["c1"][ov1], s=50, marker="x", lw=1.8, color="#d62728",
            label=f"Overflow canale diretto ({ov1.sum()} ev.)")
xx = np.linspace(0, 95, 100)
ax2.plot(xx, pendenze["c1"][0] * xx, "k--", lw=1.4, label=f"Fit lineare ($m = {pendenze['c1'][0]:.2f}$)")
ax2.axhline(109 - ped_dir["c1"].mean(), color="#d62728", ls=":", lw=1.0, alpha=0.6)
ax2.annotate("Collasso a ~108-111 ADC\nin overflow", xy=(200, 90), xytext=(155, 360),
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
             fontsize=9.5, color="#b2182b", fontweight="bold")
ax2.set_xlim(-10, 390)
ax2.set_ylim(-30, 1050)
ax2.set_xlabel("Carica canale attenuato ch_1 [ADC]")
ax2.set_ylabel("Carica canale diretto ch_7 [ADC]")
ax2.set_title("(b) Cristallo c1: linearità e overflow ADC", fontweight="bold", pad=12, y=1.18)
ax2.grid(True, alpha=0.3, ls=":")
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.5)

fig2.tight_layout()
fig2.savefig("sciami_spettro_overflow.png", dpi=300, bbox_inches="tight")
plt.show()