#!/usr/bin/env python3
"""
Punto 7 - Spettro di carica dei muoni nei cristalli di vetro al piombo.

Per ogni cristallo:
  1. piedistallo (posizione e larghezza) da un run senza segnale;
  2. carica corretta = (ADC - piedistallo);
  3. soglia di hit = N_SIGMA * larghezza del piedistallo;
  4. overflow: eventi con ADC saturato esclusi dallo spettro e contati;
  5. spettro con incertezze poissoniane + posizione del picco (fit gaussiano);
  6. (opzionale) equalizzazione rispetto a un canale di riferimento.

Uso:  python charge_spectrum_muoni.py            (analizza i file reali)
      python charge_spectrum_muoni.py --fake     (genera dati finti per testare)
"""

"""
Punto 7 - Analisi dello spettro di carica dei muoni nei cristalli di vetro al piombo.

Pipeline eseguita per ciascuno dei 6 cristalli (matrice 2x3):
1. Filtraggio eventi validi tramite maschere CAMAC Q/X ('FFF').
2. Stima robusta del piedistallo (mediana e MAD riscalata con limite di
   quantizzazione 1/sqrt(12)) da un run dedicato senza segnale.
3. Sottrazione del piedistallo in conteggi ADC, identificazione degli eventi
   in saturazione (overflow >= ADC_MAX) e selezione degli hit sopra soglia
   (N_SIGMA * sigma_ped).
4. Costruzione degli spettri con incertezze poissoniane (sqrt(N)) e stima della
   posizione del picco tramite fit gaussiano locale ristretto alla cima.
5. Equalizzazione dei guadagni rispetto al canale di riferimento (REF_CH)
   tramite fattori moltiplicativi k_i = picco_ref / picco_i con propagazione
   degli errori.

================================================================================
SCHEMA DELLE VARIABILI DI OUTPUT (in memoria nel blocco __main__)
================================================================================
- ped_all (pd.DataFrame) : piedistalli di tutti i 12 canali ('ch_1'..'ch_12').
- ped     (pd.DataFrame) : [STAMPATA A TERMINALE] sottoinsieme di ped_all per i
                           soli 6 cristalli (indice: 'ch', arrotondata a 3 decimali):
                             * ped     : posizione piedistallo (mediana) [ADC]
                             * sigma   : larghezza piedistallo (MAD riscalata) [ADC]
                             * ped_err : errore statistico sulla mediana [ADC]
                             * n       : numero di eventi validi del run piedistallo
- muons   (pd.DataFrame) : eventi validi del run muoni (colonne: 'event', 'time_s',
                           'q_mask_hex', 'x_mask_hex', 'ch_1'..'ch_12').
- q       (dict)         : {ch: np.ndarray} cariche corrette (raw - ped) [ADC].
- hit     (dict)         : {ch: np.ndarray[bool]} maschera degli hit validi
                           (True se non saturato e q > thr).
- summary (pd.DataFrame) : [STAMPATA A TERMINALE E SALVATA IN CSV] tabella finale
                           per canale (indice: 'ch', stampata a 4 decimali):
                             * N             : eventi totali validi analizzati
                             * n_overflow    : conteggio eventi saturati (>= ADC_MAX)
                             * frac_overflow : frazione di eventi in overflow
                             * thr           : soglia di hit (N_SIGMA * sigma) [ADC]
                             * n_hit         : numero di eventi hit validi
                             * hit_frac      : frazione di hit (n_hit / N)
                             * hit_frac_err  : errore binomiale su hit_frac
                             * q_mean        : carica media dei soli hit [ADC]
                             * q_mean_err    : errore standard sulla media [ADC]
                             * peak          : posizione picco (fit gaussiano) [ADC]
                             * peak_err      : incertezza su peak dal fit [ADC]
                             * eq_factor     : fattore equalizzazione k_i = peak_ref/peak_i
                             * eq_factor_err : errore propagato su eq_factor
- fig1    (Figure)       : [MOSTRATA A SCHERMO E SALVATA] griglia 2x3 degli spettri.
- fig2    (Figure)       : [MOSTRATA A SCHERMO E SALVATA] prima/dopo equalizzazione.

================================================================================
RIEPILOGO OUTPUT PRODOTTI ALL'ESECUZIONE
================================================================================
1. Stampati a terminale (stdout):
   - Conteggio eventi letti e scartati per maschera Q/X (da load_adc() per entrambi i file).
   - Tabella 'ped' arrotondata a 3 cifre decimali.
   - Tabella 'summary' arrotondata a 4 cifre decimali.
2. Visualizzati a schermo (finestre interattive matplotlib):
   - 'fig1' e 'fig2' tramite plt.show().
3. Salvati su disco (nella cartella da cui lanci lo script):
   - 'riepilogo_spettri.csv' : esportazione completa del DataFrame 'summary'.
   - 'spettri_carica.png'    : salvataggio grafico di 'fig1' (150 dpi).
   - 'equalizzazione.png'    : salvataggio grafico di 'fig2' (150 dpi).
   - 'muoni_finti.csv'       : generato solo se lanciato con '--fake'.

Uso:
  python charge_spectrum_muoni.py          # analizza i file reali
  python charge_spectrum_muoni.py --fake   # genera dati simulati per test
"""


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ----------------------------------------------------------------------
# CONFIGURAZIONE: da adattare alla vostra misura
# ----------------------------------------------------------------------
PED_FILE = "piedistallo_dualtimer.csv"       # run di piedistallo (nessun segnale in tempo)
MUON_FILE = "muon_ucd.csv"     # run con trigger muoni (stesso formato)
# Canali ADC collegati ai 6 cristalli (ATTENZIONE: verificare la channel map!)
CRYSTAL_CH = ["ch_7", "ch_8", "ch_9", "ch_10", "ch_11", "ch_12"]
ADC_MAX = 1023                # fondo scala in conteggi (controllare sul manuale 2249A)
LSB_PC = 0.25                 # pC/conteggio: PLACEHOLDER, usare il valore del punto 4
N_SIGMA = 9                   # soglia di hit in unita' di sigma del piedistallo
BIN_COUNTS = 4                # larghezza dei bin dello spettro in conteggi ADC
REF_CH = "ch_7"               # canale di riferimento per l'equalizzazione
VALID_MASK = "FFF"            # Q/X mask attesa se tutti i 12 canali hanno risposto


# ----------------------------------------------------------------------
# LETTURA DATI
# ----------------------------------------------------------------------
def load_adc(path):
    """
    Carica i dati grezzi acquisiti dall'ADC CAMAC da un file CSV e filtra gli eventi validi.

    Forza la lettura delle maschere esadecimali Q (Response) e X (Command Accepted) (se si vede file csv si vede che ha due colonne FFF che indicano che lettura è ok)
    come stringhe per evitare conversioni numeriche errate, e seleziona solo gli
    eventi in cui tutti i 12 canali hanno risposto correttamente (VALID_MASK).

    Parametri:
        path (str | Path): percorso del file CSV da leggere.

    Restituisce:
        pd.DataFrame: tabella contenente solo gli eventi validi, con indice reimpostato.
    """

    # le maschere vanno lette come stringhe (es. "123" non deve diventare un int)
    df = pd.read_csv(path, dtype={"q_mask_hex": str, "x_mask_hex": str})
    ok = (df["q_mask_hex"].str.upper() == VALID_MASK) & \
         (df["x_mask_hex"].str.upper() == VALID_MASK)
    print(f"{path}: {len(df)} eventi, {(~ok).sum()} scartati per maschera Q/X")
    return df[ok].reset_index(drop=True)


# ----------------------------------------------------------------------
# PIEDISTALLO
# ----------------------------------------------------------------------
def measure_pedestal(df, channels):

    """
    Stima la posizione e la larghezza del piedistallo elettronico per ciascun canale.

    Utilizza stimatori robusti contro eventuali raggi cosmici spuri presenti nel run:
    - posizione: mediana dei conteggi ADC;
    - larghezza (sigma): MAD (Median Absolute Deviation) riscalata di 1.4826 per
      equivalere alla deviazione standard gaussiana, con limite inferiore fissato
      all'errore di quantizzazione ADC (1 / sqrt(12) ≈ 0.29 conteggi);
    - incertezza sulla posizione: errore statistico sulla mediana (1.253 * sigma / sqrt(N)).

    Parametri:
        df (pd.DataFrame): dati del run di piedistallo già filtrati.
        channels (list[str]): nomi delle colonne dei canali da analizzare.

    Restituisce:
        pd.DataFrame: tabella indicizzata per canale ('ch') con colonne
                      'ped', 'sigma', 'ped_err' e numero di eventi 'n'.
    """
    
    rows = []
    for ch in channels:
        x = df[ch].to_numpy(float)
        ped = np.median(x)                              # posizione robusta
        sigma = 1.4826 * np.median(np.abs(x - ped))     # MAD (Median Absolute Deviation): riscalata cosi equivale a incertezza gauss se i dati sono gaussiani
        # i conteggi sono interi: la sigma non puo' scendere sotto la
        # quantizzazione, LSB/sqrt(12) ~ 0.29 conteggi
        sigma = max(sigma, 1 / np.sqrt(12))

        ped_err = 1.253 * sigma / np.sqrt(len(x))       # errore sulla mediana
        rows.append(dict(ch=ch, ped=ped, sigma=sigma, ped_err=ped_err, n=len(x))) # dizionario risultati 
    return pd.DataFrame(rows).set_index("ch") # colonna dei parametri piedistallo indicizzata


# ----------------------------------------------------------------------
# FIT DEL PICCO
# ----------------------------------------------------------------------
def gauss(x, a, mu, s):
    """
    Valuta una funzione gaussiana a tre parametri.

    Parametri:
        x (array-like): punti in cui valutare la funzione.
        a (float): ampiezza (altezza del picco).
        mu (float): valore centrale (media/moda della gaussiana).
        s (float): deviazione standard (larghezza).

    Restituisce:
        np.ndarray: valori della gaussiana calcolati in x.
    """
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2)


def fit_peak(centers, counts):

    """
    Determina la posizione del picco dei muoni tramite un fit gaussiano locale.

    Per evitare che la coda asimmetrica ad alta carica distorca il fit, individua
    il massimo su un istogramma smussato (media mobile a 3 bin) e restringe il fit
    ai soli bin contigui al massimo con conteggi superiori al 40% del picco (+1 bin
    di margine per lato), pesando ogni bin con l'errore poissoniano sqrt(N).

    Parametri:
        centers (np.ndarray): centri dei bin dell'istogramma (solo eventi hit).
        counts (np.ndarray): conteggi per ciascun bin.

    Restituisce:
        tuple[float, float, float]: (mu, errore_mu, sigma) del picco fittato,
                                    oppure (NaN, NaN, NaN) se il fit fallisce.
    """


    # istogramma smussato per trovare il massimo senza farsi ingannare dal rumore = Media mobile su 3 bin adiacenti
    smooth = np.convolve(counts, np.ones(3) / 3, mode="same")
    i0 = int(np.argmax(smooth))
    mu0, a0 = centers[i0], counts[i0] # Stime iniziali di centro e altezza per il fit
    # finestra di fit: bin contigui al massimo con conteggi > 40% del massimo
    lo, hi = i0, i0
    while lo > 0 and smooth[lo - 1] > 0.2 * smooth[i0]:
        lo -= 1
    while hi < len(counts) - 1 and smooth[hi + 1] > 0.2 * smooth[i0]:
        hi += 1

    # Aggiunge 1 bin di margine per lato, evitando di uscire dai bordi dell'array (0 e len-1)
    lo, hi = max(lo - 1, 0), min(hi + 1, len(counts) - 1)
    
    m = np.zeros(len(counts), bool)                      # Crea una maschera booleana (tutti False)
    m[lo:hi + 1] = True                                  # Imposta True solo sui bin dentro la finestra [lo, hi]
    
    # Stima iniziale di sigma (metà larghezza della finestra, con minimo 1e-3 per evitare divisioni per 0)
    s0 = max((centers[hi] - centers[lo]) / 2, 1e-3)

    # Servono almeno 4 punti per fittare 3 parametri (almeno 1 grado di libertà)
    if m.sum() < 4:
        return np.nan, np.nan, np.nan
    
    try:
        popt, pcov = curve_fit(
            gauss, centers[m], counts[m],                # Fitta la gaussiana solo sui bin selezionati da m
            p0=[a0, mu0, s0],                            # Parametri di partenza
            sigma=np.sqrt(np.maximum(counts[m], 1)),     # Errore poissoniano sqrt(N) per bin (minimo 1)
            absolute_sigma=True                          # Indica che sigma sono errori reali -> pcov dà gli errori veri
        )
        # Restituisce: mu fittato, incertezza su mu (radice della varianza in pcov), sigma fittata
        return popt[1], np.sqrt(pcov[1, 1]), abs(popt[2])
    except RuntimeError:
        return np.nan, np.nan, np.nan                    # Se il fit non converge, restituisce NaN senza bloccare lo script


# ----------------------------------------------------------------------
# ANALISI DELLO SPETTRO
# ----------------------------------------------------------------------
def analyse(df, ped, channels): 

    """
    Sottrae il piedistallo, applica la soglia di hit e calcola le statistiche per canale.

    Identifica innanzitutto gli eventi in saturazione (raw >= ADC_MAX) per escluderli
    dal calcolo della carica media e dagli spettri. Definisce quindi un hit valido
    come un evento non saturato con carica corretta superiore a N_SIGMA * sigma_ped.

    Parametri:
        df (pd.DataFrame): dati del run con trigger muoni.
        ped (pd.DataFrame): tabella dei piedistalli restituita da measure_pedestal().
        channels (list[str]): lista dei 6 canali collegati ai cristalli.

    Restituisce:
        tuple[dict, dict, pd.DataFrame]:
            - q: dizionario {canale: array carica corretta da piedistallo in conteggi ADC};
            - hit: dizionario {canale: maschera booleana degli hit validi};
            - summary: DataFrame indicizzato per canale con conteggi di overflow,
              soglia, frazione di hit (con errore binomiale) e carica media degli hit.
    """

    q, hit, summary = {}, {}, []                       # Dizionari per gli array e lista per la tabella finale
    for ch in channels:
        raw = df[ch].to_numpy(float)                   # Conteggi ADC grezzi del canale
        overflow = raw >= ADC_MAX                      # Maschera True dove l'ADC è saturato (>= 1023)
        good = ~overflow                               # Maschera True per gli eventi non saturati

        qc = (raw - ped.loc[ch, "ped"])                # Sottrae il piedistallo 
        thr = N_SIGMA * ped.loc[ch, "sigma"]           # Soglia di hit (es. 5 * sigma) 
        h = good & (qc > thr)                          # Hit valido: non in overflow E sopra soglia
        
        n_tot, n_hit = len(raw), int(h.sum())          # Eventi totali ed eventi sopra soglia
        f = n_hit / n_tot                              # Frazione di hit
        summary.append(dict(                           # crea dizionario risultati
            ch=ch, N=n_tot, n_overflow=int(overflow.sum()),
            frac_overflow=overflow.mean(),             # Frazione di eventi saturati
            thr=thr, n_hit=n_hit, hit_frac=f,
            hit_frac_err=np.sqrt(f * (1 - f) / n_tot), # Errore binomiale sulla frazione di hit
            q_mean = qc[h].mean() if n_hit > 1  else np.nan, # Carica media dei soli hit
            # Errore standard sulla media: deviazione standard / sqrt(N_hit)
            q_mean_err=qc[h].std(ddof=1) / np.sqrt(n_hit) if n_hit > 1 else np.nan,
        ))
        q[ch], hit[ch] = qc, h                         # Salva carica corretta e maschera hit del canale
    return q, hit, pd.DataFrame(summary).set_index("ch")


def make_hist(values, lo, hi, width):

    """
    Costruisce un istogramma a bin uniformi con incertezze di conteggio poissoniane.

    Parametri:
        values (array-like): dati da istogrammare.
        lo (float): estremo inferiore del primo bin.
        hi (float): estremo superiore dell'intervallo.
        width (float): larghezza costante di ciascun bin.

    Restituisce:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            centri dei bin, conteggi per bin ed errore statistico sqrt(N).
    """

    edges = np.arange(lo, hi + width, width)           # Bordi dei bin da lo a hi con passo width
    counts, _ = np.histogram(values, bins=edges)       # Conta quanti eventi cadono in ogni bin
    return 0.5 * (edges[1:] + edges[:-1]), counts, np.sqrt(counts)


def spectra_table_and_plot(q, hit, ped, summary, channels, logy=True):

    """
    Genera la figura 2x3 degli spettri di carica e salva i risultati del fit del picco.

    Per ciascun cristallo mostra lo spettro completo (inclusa la coda del piedistallo
    per visualizzare il taglio della soglia), sovrappone il fit gaussiano locale sul
    picco degli hit e aggiorna il DataFrame 'summary' con 'peak_adc' e 'peak_err_adc'.

    Parametri:
        q (dict): cariche corrette per canale.
        hit (dict): maschere booleane degli hit per canale.
        ped (pd.DataFrame): tabella dei piedistalli.
        summary (pd.DataFrame): tabella riassuntiva da aggiornare in-place.
        channels (list[str]): lista dei 6 canali dei cristalli.
        logy (bool): se True, imposta la scala logaritmica sull'asse delle ordinate.

    Restituisce:
        matplotlib.figure.Figure: figura con i 6 spettri pronta per il salvataggio.
    """
 
    width = BIN_COUNTS                         # Larghezza di un bin 
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharex=True) # Griglia 2x3 con asse X condiviso
    mpv, mpv_err = {}, {}
    
    for ax, ch in zip(axs.ravel(), channels):          # Cicla insieme sui 6 riquadri e sui 6 canali
        hi = (ADC_MAX - ped.loc[ch, "ped"])            # Carica massima misurabile prima dell'overflow
        
        # 1. Disegna lo spettro completo (da -10 conteggi fino a hi) per mostrare piedistallo e soglia
        c, n, e = make_hist(q[ch][q[ch] > -10 ], -10 , hi, width)           # c centri bin, n conteggi bin, e errori poisson fatti da make_hist
        ax.bar(c, n, width=width, yerr=e, capsize=2, color="steelblue", edgecolor="black", linewidth=0.5, alpha=0.8, label="Dati")   # plot histogramma con piedistallo
        
        # 2. Usa solo gli eventi sopra soglia (hit) per cercare e fittare il picco dei muoni
        ch_c, ch_n, _ = make_hist(q[ch][hit[ch]], 0, hi, width)
        mu, mu_e, s = fit_peak(ch_c, ch_n.astype(float))
        mpv[ch], mpv_err[ch] = mu, mu_e
        
        if np.isfinite(mu):                            # Se il fit è riuscito (non è NaN), disegna la gaussiana
            xx = np.linspace(mu - 3 * s, mu + 3 * s, 200)
            amp = ch_n[np.argmin(np.abs(ch_c - mu))]   # Altezza approssimata del bin più vicino al picco
            ax.plot(xx, gauss(xx, amp, mu, s), "r-", label=f"picco {mu:.1f}±{mu_e:.1f} ADC")
            
        ax.axvline(summary.loc[ch, "thr"], color="b", ls="--", label="soglia hit") # Linea verticale soglia
        if logy:
            ax.set_yscale("log")                       # Scala logaritmica sull'asse Y
        ax.set(title=ch, xlabel = "Carica [conteggi ADC]", ylabel=f"Eventi / {width} conteggi")
        ax.legend(fontsize=7)
        
    fig.suptitle("Spettri di carica (piedistallo sottratto)")
    fig.tight_layout()                                 # Evita sovrapposizioni tra titoli e assi
    summary["peak"] = pd.Series(mpv)                # Aggiunge la colonna dei picchi alla tabella
    summary["peak_err"] = pd.Series(mpv_err)        # Aggiunge la colonna degli errori sul picco
    return fig

# ----------------------------------------------------------------------
# EQUALIZZAZIONE (osservabile = posizione del picco)
# ----------------------------------------------------------------------
def equalise( q, hit, summary, channels, ref):

    """
    Calcola i fattori di equalizzazione tra i canali e confronta gli spettri prima/dopo.

    Definisce per ogni canale il fattore moltiplicativo k_i = peak_ref / peak_i
    rispetto al canale di riferimento 'ref', propagando in quadratura gli errori
    relativi dei due picchi. Aggiorna 'summary' e produce un grafico comparativo.

    Parametri:
        q (dict): cariche corrette per canale.
        hit (dict): maschere booleane degli hit per canale.
        summary (pd.DataFrame): tabella riassuntiva contenente 'peak_adc' e 'peak_err_adc'.
        channels (list[str]): lista dei 6 canali dei cristalli.
        ref (str): nome del canale scelto come riferimento (es. 'ch_1').

    Restituisce:
        matplotlib.figure.Figure: figura affiancata con gli spettri sovrapposti
                                  prima e dopo l'equalizzazione.
    """

    p, pe = summary["peak"], summary["peak_err"]
    k = p[ref] / p                                     # Fattore moltiplicativo per allineare ogni canale a ref
    # Propagazione degli errori relativi in quadratura per il rapporto k = p_ref / p_i
    k_err = k * np.sqrt((pe / p) ** 2 + (pe[ref] / p[ref]) ** 2)
    summary["eq_factor"], summary["eq_factor_err"] = k, k_err
    
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True) # 2 grafici affiancati: prima e dopo
    for ch in channels:
        hi = 1.5 * np.nanmax(p)
        for ax, scale in zip(axs, (1.0, k[ch])):       # scale=1.0 (grezzo), scale=k[ch] (equalizzato)
            c, n, _ = make_hist(q[ch][hit[ch]] * scale, 0, hi, BIN_COUNTS )
            ax.step(c, n, where="mid", label=ch)       # Istogramma a gradini per sovrapporre i 6 canali
    axs[0].set(title="Prima dell'equalizzazione", xlabel="Carica [ADC]", ylabel="Eventi")
    axs[1].set(title=f"Dopo (riferimento {ref})", xlabel="Carica equalizzata [ADC]")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------
# DATI FINTI (solo per provare il codice senza dati veri)
# ----------------------------------------------------------------------
def make_fake_muons(path, ped_df, n=20000, seed=1):
    """
    Genera un file CSV sintetico di eventi muoni per testare la pipeline di analisi.

    Simula n eventi su 12 canali sommando al piedistallo misurato un segnale
    distribuito secondo una Gamma (con probabilità 60% per canale) e rumore
    gaussiano, salvando il risultato nel formato CSV prodotto dal DAQ CAMAC.

    Parametri:
        path (str | Path): percorso in cui salvare il file CSV simulato.
        ped_df (pd.DataFrame): tabella dei piedistalli reali da usare come base.
        n (int): numero di eventi da generare (default 20000).
        seed (int): seme per il generatore di numeri casuali (riproducibilità).
    """
    rng = np.random.default_rng(seed)
    out = {"event": np.arange(1, n + 1), "time_s": np.cumsum(rng.exponential(0.05, n)),
           "q_mask_hex": "FFF", "x_mask_hex": "FFF"}
    for i in range(1, 13):
        ch = f"ch_{i}"
        ped = ped_df.loc[ch, "ped"] if ch in ped_df.index else 20
        sig = rng.gamma(9, 100 / 9 * (1 + 0.1 * i), n) * (rng.random(n) < 0.6)  # "muoni"
        out[ch] = np.clip(np.round(ped + sig + rng.normal(0, 0.4, n)), 0, ADC_MAX).astype(int)
    pd.DataFrame(out).to_csv(path, index=False)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 1. Misura i piedistalli su tutti e 12 i canali del file PED_FILE
    ped_all = measure_pedestal(load_adc(PED_FILE), [f"ch_{i}" for i in range(1, 13)])
    
    # 2. Se lanciato con "--fake", genera e usa i dati finti al posto di MUON_FILE
    if "--fake" in sys.argv:
        MUON_FILE = "muoni_finti.csv"
        make_fake_muons(MUON_FILE, ped_all)
        
    ped = ped_all.loc[CRYSTAL_CH]                      # Filtra solo i 6 canali collegati ai cristalli
    print("\nPiedistalli [conteggi ADC]:\n", ped.round(3))

    # 3. Carica i muoni, esegue analisi, crea grafici ed equalizza
    muons = load_adc(MUON_FILE)
    q, hit, summary = analyse(muons, ped, CRYSTAL_CH)
    fig1 = spectra_table_and_plot(q, hit, ped, summary, CRYSTAL_CH)
    fig2 = equalise(q, hit, summary, CRYSTAL_CH, REF_CH)

    # 4. Stampa la tabella finale a schermo e salva CSV e immagini PNG su disco
    pd.set_option("display.width", 200)
    print("\nRiepilogo per cristallo:\n", summary.round(4))
    summary.to_csv("riepilogo_spettri.csv")
    fig1.savefig("spettri_carica.png", dpi=150)
    fig2.savefig("equalizzazione.png", dpi=150)
    plt.show()