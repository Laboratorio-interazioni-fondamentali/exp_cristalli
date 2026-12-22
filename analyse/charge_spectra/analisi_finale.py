"""
Analisi ADC array Cherenkov (versione corta).

Esempi:
  python analisi_cherenkov.py --muoni dati.csv --ped ped.csv --equalizza --fit
  python analisi_cherenkov.py --muoni dati.csv --ped ped.csv --atten --carica --m 3 --coinc_att ch_7 ch_2 ch_11 --log

Per togliere un cristallo basta cancellarlo da CRISTALLI (e da ATTENUATI / liste che lo citano).
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.stats import chi2
from scipy.signal import find_peaks

# ================================ CONFIGURAZIONE ================================
CRISTALLI = {"ch_2": "c2_d", "ch_3": "c3_d", "ch_4": "c4_d", "ch_6": "c6_d",      # attenuati (copie di c2, c3, c4, c6)
             "ch_7": "c1", "ch_8": "c2", "ch_9": "c3", "ch_10": "c4", "ch_11": "c5", "ch_12": "c6"}
CANALI = list(CRISTALLI)
ATTENUATI = {"ch_2": ("ch_8", 10), "ch_3": ("ch_9", 10), "ch_4": ("ch_10", 10), "ch_6": ("ch_12", 12.59)}  # canale: (copia non attenuata, attenuazione)
NORMALI = [c for c in CANALI if c not in ATTENUATI]
TRIGGER = ["ch_7", "ch_11"]                                         # sempre accesi quando si usano gli attenuati (--atten)
CANALI_ATT = ["ch_7", "ch_2", "ch_3", "ch_4", "ch_11", "ch_6"]      # carica totale e matrici nel caso con attenuati
SEMI_NORM = dict.fromkeys(CANALI, 3)                                # semi-larghezza [ADC] della zona di normalizzazione alpha
CENTRO_NORM = dict.fromkeys(CANALI, 0)                              # centro [ADC, dopo lo shift] della zona di normalizzazione (da spostare per ch_3)
SEMI_NUCLEO = dict.fromkeys(CANALI, 3)                              # semi-larghezza [ADC] del nucleo per media e sigma del piedistallo
SHIFT_MAX = dict.fromkeys(CANALI, 15)                               # massimo spostamento [ADC] del piedistallo tra run piedistallo e run dati
SHIFT_MANUALE = dict.fromkeys(CANALI, 0)                            # [ADC] spostamento a mano dei DATI rispetto al piedistallo (positivo = verso destra)
SOTTRAI = ["ch_2", "ch_3", "ch_4", "ch_6", "ch_8", "ch_9", "ch_10", "ch_12"]                          # canali con sottrazione statistica del piedistallo
RIF = "ch_7"                                                        # canale di riferimento dell'equalizzazione
FATTORI_EQ = {**dict.fromkeys(ATTENUATI, 10), **dict.fromkeys(NORMALI, 1)}   # usati se NON si equalizza: incolla qui quelli stampati
FATTORI_EQ = {                                                      # trovati con picchi da file muon_ucd
    'ch_2': 5.681, 'ch_3': 4.140, 'ch_4': 8.344, 'ch_6': 24.0104,
    'ch_7': 1.0, 'ch_8': 0.5681, 'ch_9': 0.4140, 'ch_10': 0.8344, 'ch_11': 0.5184, 'ch_12': 1.9071
}

INIZIO_FIT = dict.fromkeys(CANALI, 0)                               # [ADC] da dove parte la ricerca del picco e il fit (0 = dalla soglia)
INIZIO_FIT.update({"ch_7": 20, "ch_8": 40, "ch_9": 50, "ch_10": 30, "ch_11": 45, "ch_12": 13})  # fattori ottimizzati per essere nel minimo locale

SOGLIE_FOM = np.arange(1, 150, 0.5)                                 # soglie scandite per la FOM [ADC]
ADC_MAX = 1023                                                      # fondo scala ADC: gli eventi saturati non entrano negli spettri

ap = argparse.ArgumentParser(description="Analisi spettri ADC array Cherenkov")
ap.add_argument("--muoni", default="electron_uc_c1_c5_d_bar_p.csv", help="CSV dati")
ap.add_argument("--ped", default="piedistallo_dualtimer.csv", help="CSV piedistallo")
ap.add_argument("--atten", action="store_true", help="usa anche i 4 canali attenuati (ch_7 e ch_11 in trigger); senza: solo ch_7-12")
ap.add_argument("--soglia", choices=["ksigma", "fom"], default="fom", help="tipo di soglia")
ap.add_argument("--k", type=float, default=15, help="soglia k-sigma: k * sigma del piedistallo")
ap.add_argument("--ped_dai_dati", action="store_true", help="centro del piedistallo dal nucleo dei dati (non dal run piedistallo)")
ap.add_argument("--equalizza", action="store_true", help="calcola i fattori di equalizzazione (altrimenti usa FATTORI_EQ)")
ap.add_argument("--fit", action="store_true", help="fit gaussiana + coda esponenziale")
ap.add_argument("--carica", action="store_true", help="applica il taglio sulla carica totale")
ap.add_argument("--m", type=float, default=3, help="taglio carica = m * picco equalizzato")
ap.add_argument("--qmin", type=float, default=None, help="taglio carica assoluto [ADC equalizzati], al posto di --m")
ap.add_argument("--coinc", nargs="+", default=NORMALI, help="canali in AND per le coincidenze (solo ch_7-12)")
ap.add_argument("--coinc_att", nargs="+", default=CANALI_ATT, help="canali in AND per le coincidenze (con --atten)")
ap.add_argument("--bin", type=float, default=1, help="larghezza bin [ADC]")
ap.add_argument("--smooth", type=float, default=6, help="sigma dello smoothing gaussiano [ADC]")
ap.add_argument("--log", action="store_true", help="istogrammi in scala log")
ap.add_argument("--no_foco", action="store_true", help="assi y automatici invece che centrati sui dati sopra soglia (grafici 1-4)")
a = ap.parse_args()
CH = CANALI if a.atten else NORMALI      # canali usati
SOTTRAI = SOTTRAI if a.atten else NORMALI

# if not a.atten: # correzione manuale nel caso 6 canali vista a occhio
#     SHIFT_MANUALE["ch_10"] = 0
#     SHIFT_MANUALE["ch_12"] = 0

# if (a.atten) and (a.muoni == "muon_ucd_c1_c5_dumped.csv"):
#     SHIFT_MANUALE["ch_8"] = 0
#     SHIFT_MANUALE["ch_10"] = 0
#     SHIFT_MANUALE["ch_12"] = 0
#     SEMI_NORM = dict.fromkeys(CANALI, 3)  


# correzione shift massimo per canel tre nel caso c1_c5 per evitare che trovi altro massimo fasullo, gia lo trova bene
SHIFT_MAX["ch_3"] = 3

# ================================== FUNZIONI ==================================
def leggi(f):
    """Legge il CSV (solo i canali usati) scartando le righe incomplete."""
    d = pd.read_csv(f)[CH].dropna()

    if not a.atten:
        d = d[~d.isin([116, 117]).any(axis=1)]

    return d.reset_index(drop=True)



def nucleo(df, centro=None):
    """Media e sigma per canale degli eventi entro +-SEMI_NUCLEO dalla moda (= piedistallo)."""
    d = {c: df[c] if centro is None else df[c][(df[c] - centro[c]).abs() <= SHIFT_MAX[c]] for c in df}
    n = {c: d[c][(d[c] - d[c].round().mode()[0]).abs() <= SEMI_NUCLEO[c]] for c in df}
    return pd.DataFrame({c: [n[c].mean(), n[c].std(ddof=0)] for c in df}, index=["mu", "sigma"])


def sopra(q, t):
    """Numero di eventi con q > t, per ogni soglia t."""
    return len(q) - np.searchsorted(np.sort(q), t, side="right")


def gauss_exp(x, A, mu, s, k):
    """Gaussiana con coda esponenziale a destra, raccordata in (x - mu) / s = k."""
    t = (x - mu) / s
    return A * np.where(t < k, np.exp(-t ** 2 / 2), np.exp(k ** 2 / 2 - k * t))


# ============================ PIEDISTALLO E ISTOGRAMMI ============================
dat, ped = leggi(a.muoni), leggi(a.ped)

if a.muoni.endswith("piombo_u_c_c1c5_d_bar_damped.csv"):
    dat = dat.iloc[4000:12000].reset_index(drop=True)
    print(f"[INFO] Finestra stabile [4000:12000] applicata: {len(dat)} eventi")

p = nucleo(ped)                                   # righe: mu, sigma
mu_dat = p.loc["mu"].copy()
if a.ped_dai_dati:                                # i canali in trigger non hanno un nucleo di piedistallo nei dati
    liberi = [c for c in CH if not (a.atten and c in TRIGGER)]
    mu_dat[liberi] = nucleo(dat[liberi], p.loc["mu"]).loc["mu"].to_numpy()

mu_dat -= pd.Series(SHIFT_MANUALE)[CH]            # eventuale correzione a mano
Q, Qp = dat - mu_dat, ped - p.loc["mu"]           # dati e piedistallo con il piedistallo spostato a 0

bordi = np.arange(-40, 1024 + a.bin, a.bin)
x = (bordi[1:] + bordi[:-1]) / 2
h = {c: np.histogram(Q[c][dat[c] < ADC_MAX], bordi)[0] for c in CH}    # spettri senza eventi saturati

if not a.atten:
    for c in CH:
        for adc in (116, 117):
            i = np.argmin(abs(x - (adc - mu_dat[c])))
            h[c][i] = (h[c][i-2] + h[c][i+2]) / 2

hp = {c: np.histogram(Qp[c], bordi)[0] for c in CH}

# fattore di normalizzazione alpha = eventi dati / eventi piedistallo nella zona di normalizzazione
zona = lambda q, c: ((q - CENTRO_NORM[c]).abs() <= SEMI_NORM[c]).sum()
alpha = pd.Series({c: zona(Q[c], c) / max(zona(Qp[c], c), 1) for c in CH})

# ====================================== SOGLIA ======================================
def soglia_fom(c):
    """Soglia che massimizza FOM = S / sqrt(S+B), cercando solo oltre 2 sigma dal piedistallo."""
    s = SOGLIE_FOM[SOGLIE_FOM >= max(1.0, 2 * p.loc["sigma", c])]
    oss, fondo = sopra(Q[c], s), alpha[c] * sopra(Qp[c], s)
    return s[np.argmax((oss - fondo) / np.sqrt(np.maximum(oss, 1)))]


soglia = a.k * p.loc["sigma"] if a.soglia == "ksigma" else pd.Series({c: soglia_fom(c) for c in CH})
H = Q > soglia                                    # matrice dei colpiti (eventi x canali)


if a.atten:
    INIZIO_FIT = dict.fromkeys(CANALI, 0) 
soglia_fit = np.maximum(soglia, pd.Series(INIZIO_FIT)[CH])

# ===================== SOTTRAZIONE, MASCHERA, SMOOTHING, PICCO =====================
hs, err, hm, picco = {}, {}, {}, {}
for c in CH:
    sott = c in SOTTRAI
    hs[c] = np.maximum(h[c] - alpha[c] * hp[c], 0) if sott else h[c]                    # sottrazione statistica (min 0)
    err[c] = np.sqrt(np.maximum(h[c] + (alpha[c] ** 2 * hp[c] if sott else 0), 1))      # errore poissoniano
    hm[c] = np.where(x > soglia[c], hs[c], 0)                                           # maschera sulla soglia
    
    if a.atten:
        sopra_s = x > soglia[c]
    else:
        sopra_s = x > soglia_fit[c]
    
    liscio = gaussian_filter1d(hs[c][sopra_s].astype(float), a.smooth / a.bin, mode="nearest")   # lisciato solo sopra soglia
    pk = find_peaks(liscio, prominence=0.05 * liscio.max())[0]                                    # solo massimi interni
    picco[c] = x[sopra_s][pk[liscio[pk].argmax()] if len(pk) else liscio.argmax()]
picco = pd.Series(picco)

# ================================== EQUALIZZAZIONE ==================================
if a.equalizza:
    f = {c: picco[RIF] / picco[c] for c in CH if c not in ATTENUATI}
    f.update({c: att * f[copia] for c, (copia, att) in ATTENUATI.items() if c in CH})   # attenuato = attenuazione * fattore della sua copia
else:
    f = FATTORI_EQ
f = pd.Series(f)[CH]
E = Q * f                                         # dati equalizzati rispetto a RIF
print(pd.DataFrame({"sigma_ped": p.loc["sigma"], "alpha": alpha, "soglia": soglia, "picco": picco, "f_eq": f}).round(3))
print("FATTORI_EQ =", f.round(4).to_dict())

# ======================================= FIT =======================================
fit = {}                                          # canale: (parametri, residui)
if a.fit:
    for c in CH:
        m = (x > soglia_fit[c]) # & (x < 500)
        try:
            par, cov = curve_fit(gauss_exp, x[m], hm[c][m], p0=[hm[c].max(), picco[c], 0.3 * picco[c], 1], sigma=err[c][m],
                                 absolute_sigma=True, bounds=([0, -np.inf, 0, 0.1], [np.inf, np.inf, np.inf, 5]))
        except RuntimeError:
            print(f"{c}: fit non convergente"); continue
        res = (hm[c][m] - gauss_exp(x[m], *par)) / err[c][m]
        chi, ndof = (res ** 2).sum(), m.sum() - 4
        fit[c] = (par, res)
        print(f"{c}: " + " ".join(f"{n}={v:.3g}+-{e:.2g}" for n, v, e in zip(["A", "mu", "sigma", "k"], par, np.sqrt(np.diag(cov))))
              + f"  chi2/ndof={chi:.1f}/{ndof}  p-value={chi2.sf(chi, ndof):.3g}")

# ============================ MATRICI P(j|i) E CORRELAZIONE ============================
def matrici(canali, forza=()):
    """P(j|i) = N(i e j colpiti) / N(i colpito) e correlazione di Pearson delle cariche; 'forza' = canali sempre colpiti."""
    Hs = H[canali].copy()
    Hs.loc[:, Hs.columns.isin(forza)] = True
    n = Hs.astype(int).T @ Hs.astype(int)
    return n.div(np.diag(n), axis=0), Q.loc[Hs.any(axis=1), canali].corr()


gruppi = {"ch_7-12": matrici(NORMALI)}
if a.atten:
    gruppi["ch_7,2,3,4,11,6 (ch_7 e ch_11 trigger)"] = matrici(CANALI_ATT, TRIGGER)
for nome, (P, C) in gruppi.items():
    print(f"\n=== {nome} ===\nP(colonna | riga):\n{P.round(3)}\nCorrelazione:\n{C.round(3)}")

# ============================== MASCHERE (dati equalizzati) ==============================
canali_q = CANALI_ATT if a.atten else CH
mc = H[a.coinc_att if a.atten else a.coinc].all(axis=1)                       # coincidenze: AND dei canali scelti
qmin = a.qmin if a.qmin is not None else a.m * picco[RIF]
mq = E[canali_q].sum(axis=1) > qmin if a.carica else pd.Series(True, index=E.index)   # taglio sulla carica totale

print(f"\nEventi totali {len(Q)} | dopo carica {mq.sum()} | dopo coincidenze {mc.sum()} | dopo entrambe {(mq & mc).sum()}"
      + (f"   (carica totale > {qmin:.0f})" if a.carica else "   (taglio carica non attivo)"))
print(pd.DataFrame({"sopra soglia": H.sum(), "dopo carica": H[mq].sum(), "dopo coinc.": H[mc].sum(), "dopo entrambe": H[mq & mc].sum()}))

# ====================================== GRAFICI ======================================
def griglia(titolo, disegna, hist=True, foco=True, xlabel="Carica [ADC]", ylabel="Conteggi"):
    """Una figura con un pannello per canale. In lineare l'asse y e' tarato sui dati sopra soglia (il picco del piedistallo esce dal grafico)."""
    if a.atten:
            ncol = 2
            nrow = (len(CH) + 1) // 2
            figsize = (5.5 * ncol, 3.2 * nrow)
    else:
        nrow = 2
        ncol = (len(CH) + 1) // 2
        figsize = (5 * ncol, 8)

    fig, assi = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)

    for ax, c in zip(assi.flat, CH):
            disegna(ax, c)
            ax.set_title(f"{c} ({CRISTALLI[c]})", fontsize=15)
            ax.set_xlabel(xlabel, fontsize=15)
            ax.set_ylabel(ylabel, fontsize=15)
            ax.tick_params(axis="both", labelsize=13)
            ax.grid(axis="y", alpha=0.25)

            if hist and a.log:
                ax.set_yscale("log")
                ax.set_ylim(bottom=0.5)
            elif hist and foco and not a.no_foco:
                ax.set_ylim(0, 1.3 * h[c][x > soglia[c]].max())

    fig.suptitle(titolo, fontsize=19)

    if a.atten:
        fig.subplots_adjust(
                    top=0.960,
                    bottom=0.050,
                    left=0.070,
                    right=0.985,
                    hspace=0.59,
                    wspace=0.13
                )
    else:
        fig.subplots_adjust(
                    top=0.930,
                    bottom=0.065,
                    left=0.040,
                    right=0.995,
                    hspace=0.228,
                    wspace=0.146
                )


def dati_e_ped(ax, c):
    ax.stairs(h[c], bordi, label="dati", color="blue")
    ax.stairs(alpha[c] * hp[c], bordi, label="piedistallo x alpha", color = "red")
    ax.axvline(soglia[c], color="green", ls="--", label="soglia")
    ax.legend(fontsize=14)


def sottratti(ax, c):
    ax.stairs(hs[c], bordi, label="sottratto" if c in SOTTRAI else "non sottratto", color = "blue")
    # ax.axvline(soglia[c], color="r", ls="--", label="soglia")
    ax.legend(fontsize=14)


def maschera_e_fit(ax, c):
    m1 = x > soglia_fit[c]
    m  = (x > soglia[c]) & (hm[c] > 0)
    ax.errorbar(x[m], hm[c][m], err[c][m], fmt=".", ms=3, lw=0.5, label="sopra soglia", color="blue")
    ax.axvline(picco[c], color="g", label=f"picco {picco[c]:.0f}")
    ax.axvline(soglia_fit[c] , color="orange", ls="--", label=f"soglia fit")
    if c in fit: ax.plot(x[m1], gauss_exp(x[m1], *fit[c][0]), "r", label="fit")
    ax.legend(fontsize=14)
    ax.set_xlim(-50, 1024)


def residui(ax, c):
    if c in fit: ax.plot(x[(x > soglia_fit[c]) ], fit[c][1], ".", ms=3, color="blue")
    ax.axhline(0, color="red", lw=1) # & (x < 500 )



griglia("1) dati con piedistallo spostato a 0", lambda ax, c: ax.stairs(h[c], bordi, color= "blue"))
griglia("2) dati e piedistallo (x alpha)", dati_e_ped)
griglia("3) dati dopo la sottrazione statistica", sottratti)
griglia("4) sottratti, sopra soglia" + (" + fit" if a.fit else ""), maschera_e_fit)
if a.fit:
    griglia("Residui del fit", residui, hist=False, ylabel="Residui normalizzati")

fig, assi = plt.subplots(len(gruppi), 2, figsize=(12, 5.5 * len(gruppi)), squeeze=False)    # matrici a scacchiera
for (nome, (P, C)), riga in zip(gruppi.items(), assi):
    for ax, M, vmin, tit in zip(riga, (P, C), (0, -1), ("P(colonna | riga)", "correlazione")):
        ax.imshow(M, vmin=vmin, vmax=1, cmap="RdYlGn"); ax.set_title(f"{nome}\n{tit}")
        ax.set_xticks(range(len(M))); ax.set_xticklabels(M.columns); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index)
        for (i, j), v in np.ndenumerate(M): ax.text(j, i, f"{v:.2f}", ha="center", va="center")
fig.tight_layout()

bordi_eq = np.arange(-50, 10_000, a.bin)
for titolo, m in [("5) taglio sulla carica totale", mq),
                  ("6) taglio sulle coincidenze", mc),
                  ("7) carica totale + coincidenze", mq & mc)]:
    griglia(titolo, lambda ax, c: ax.hist(E.loc[m, c], bordi_eq, histtype="step"),
            foco=False, xlabel="Carica equalizzata [ADC]")
plt.show()
