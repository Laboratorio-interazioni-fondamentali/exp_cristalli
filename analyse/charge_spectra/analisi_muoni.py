
"""
USO DA TERMINALE:
  python nome_script.py --muoni muon_ucd.csv --ped piedistallo_dualtimer.csv --out risultati_analisi --log

Opzioni (tutte facoltative, usano i default se omesse): 
(se si vuole usare senza terminale andare infondo nel main e cambiare valori default delle argparse)

  --muoni : percorso del CSV dei muoni 
  --ped   : percorso del CSV del piedistallo 
  --out   : cartella in cui salvare grafici e TXT (default: risultati_analisi)
  --log   : imposta la scala Y logaritmica nei grafici (default: lineare)
"""
"""
================================================================================
 ANALISI SPETTRO MUONI - ARRAY CHERENKOV (VETRO AL PIOMBO SF57)
================================================================================
Analizza i dati ADC dei 6 cristalli (ch_7..ch_12) per estrarre il picco muonico:
1. Calibra e sottrae il piedistallo, rimuovendo i bin difettosi (116, 117).
2. Genera 3 varianti dello spettro: sottrazione statistica, taglio FoM e taglio 9*sigma.
3. Calcola le matrici 6x6 di correlazione e probabilità condizionata tra cristalli.
4. Stima il picco su ogni canale/variante con 3 fit empirici (P1: Smooth max,
   P2: Gauss+retta, P4: Moyal) e salva grafici PNG e tabelle TXT.
================================================================================
"""

## QUELLO SOTTO PER ORA NON È VERO





"""
================================================================================
 ANALISI SPETTRO MUONI - ARRAY CHERENKOV (VETRO AL PIOMBO SF57)

================================================================================

COSA FA QUESTO SCRIPT
--------------------
Analizza i dati dei 6 cristalli Cherenkov (canali ADC ch_7 .. ch_12) per
ricavare lo spettro in carica dei muoni cosmici, trovare il picco di ciascun
canale con relative incertezze ed equalizzare la risposta in energia.

I FILE CHE SERVONO
------------------
1. File PIEDISTALLO (es. piedistallo_dualtimer.csv): run con trigger casuale,
   senza particelle -> ci dice com'è fatto il solo rumore di fondo.
2. File MUONI (es. muon_ucd.csv): run con trigger sugli scintillatori ->
   contiene sia eventi con passaggio di muoni sia eventi vuoti (piedistallo).
3. [Opzionali] Un file ROOT del Monte Carlo (altrimenti lo script usa la
   simulazione già integrata qui dentro) e un CSV con la curva QE(lambda).

I 4 PASSI DELL'ANALISI 
------------------------------------------
1. Pulizia e centratura del piedistallo:
   - Nei dati il piedistallo è molto stretto ma si sposta
     di qualche conteggio tra un run e l'altro: lo ricalcolo quindi
     direttamente dagli eventi "vuoti" del run muoni (controllando anche
     eventuali derive nel tempo).
   - Aggiungo un piccolo rumore uniforme (-0.5, +0.5) per smussare i
     gradini discreti dell'ADC e scarto eventuali codici ADC difettosi
     comuni a tutti i canali.

2. Separazione tra segnale e fondo (due metodi a confronto):
   - Sottrazione statistica: prendo la forma del piedistallo, la
     normalizzo sul lato sinistro (Q < 0, dove c'è solo rumore) e la
     sottrggo bin per bin dallo spettro dei muoni.
   - Taglio ottimale (FoM): provo diverse soglie Q_cut e sceglo quella
     che massimizza la significanza S / sqrt(S + B).

3. Stima del picco muonico ed errori:
   - Calcolo il picco in 4 modi diversi per essere sicuri del risultato:
       * P1: massimo dell'istogramma reso smooth (senza assumere forme);
       * P2: fit locale con una Gaussiana + fondo lineare;
       * P3: fit fisico usando la distribuzione dei percorsi L [cm] nei
             cristalli simulata dal Monte Carlo (spiega anche la "spalla"
             a bassa carica dovuta ai muoni che tagliano gli spigoli);
       * P4: fit veloce con una distribuzione di Moyal (controllo extra).
   - Stimo l'errore statistico (via Bootstrap) e quello sistematico
     (variando soglie, binning, baseline e finestre di fit).

4. Fisica Cherenkov ed equalizzazione:
   - Integro la formula di Frank-Tamm per sapere quanti fotoni e quanta
     energia Cherenkov [keV/cm] vengono emessi nel vetro SF57.
   - Converto i conteggi ADC di ogni cristallo in keV equivalenti per
     confrontare i 6 canali sulla stessa scala.

COSA PRODUCE IN OUTPUT
----------------------
Una cartella con i grafici diagnostici (piedistalli, sottrazione, curva FoM,
spettri fittati, percorsi MC) e le tabelle CSV con tutti i risultati numerici.
================================================================================
"""


# ==============================================================================
# 1: IMPORTAZIONI, CONFIGURAZIONE E PARAMETRI DA TERMINALE
# ==============================================================================

import argparse
import warnings
from pathlib import Path
import os
import numpy as np
import pandas 
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit, least_squares, minimize
from scipy.signal import find_peaks
from scipy.special import ndtr
from scipy.stats import moyal

import matplotlib

import uproot # pacchetto per leggere file root

# Imposta True se vuoi aprire le finestre grafiche a schermo;
# lascia False per salvare direttamente i PNG senza bloccare lo script.

MOSTRA_FIGURE = False
if not MOSTRA_FIGURE:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------
# PARAMETRI PRINCIPALI (modificabili qui o via terminale)
# ------------------------------------------------------------------------------

# Canali dell'ADC LeCroy 2249A (10 bit, 0..1023) collegati ai 6 cristalli SF57.
CANALI_CRISTALLI = [f"ch_{i}" for i in range(7, 13)]
ADC_FONDO_SCALA = 1023

# Associazione canale ADC -> indice cristallo nel Monte Carlo (0..5 = c11..c32)
MAPPA_CRISTALLI = {c: k for k, c in enumerate(CANALI_CRISTALLI)}
NOMI_CRISTALLI_MC = ["c11", "c12", "c21", "c22", "c31", "c32"]

# --- 1. Piedistallo e soglie ---
RICERCA_PED_MAX_ADC = 20       # Cerca il picco di baseline solo sotto questo codice
SEMI_FINESTRA_PED = 2          # finestra attorno al max del piedistallo dove si calcola centro 
SEMI_FINESTRA_NORM = 3.0       # finestra (+/-) attorno al max per normalizzare rumore


# --- 2. parametri istogrammi e ricerca picco -------------
K_SIGMA = 20.0                   # Soglia in sigma per distinguere un hit muone
LARGHEZZA_BIN = 4.0             # larghezza in adc dei bin
Q_HIST_MAX = 900                # carica massima istogramma evita overflow 
Q_HIST_MIN = -5                 # carica minima mostrata dopo sottrazione piedistallo (negativa)


# per metodo 1
SMOOTHING_CONTEGGI = 8.0        # slisciamento della curva per evitare di appioppare massimo a picco casuale
#per metodo 2
FINESTRA_P2 = (0.4, 0.6)      # intervallo attorno al picco dove fittare la gaussiana
# per metodo 4
Q_MAX_FIT_P4 = 450            # massimo fit moyal

N_BOOTSTRAP = 30                # numero riestrazioni per calcolare errore statistico



# --- 3. file montecarlo 

FILE_MC_ROOT = "montecarlo_cristalli.root" 

# ---- 4. parametri per Frank-Tham -------- inserire parametri PTM !


LAMDA_MIN = 300.0
LAMBDA_MAX = 650.0

INDICE_RIFRAZIONE = 1.9

BETA_MUONE = 1                  # approssimo tutti muoni come relativistici
QE_MEDIA = None                 # efficenza quantica media se vogliamo possiamo inserirla :)

# ----- BIN ESCLUSI PERCHE BRUTTI

BIN_BRUTTI = [116, 117]


# ==============================================================================
# BLOCCO 2: LETTURA DEI CAMMINI DAL FILE ROOT DEL MONTE CARLO
# ==============================================================================

def carica_percorsi_root(percorso_root:str = FILE_MC_ROOT) -> list[tuple[np.ndarray, np.ndarray]]:
    # leggere tree T e prende R distanze nei cristalli 
    R_metri = uproot.open(percorso_root)["T"]["R"].array(library = "np")

    # crea istrogrammi R

    template_cristallo = []
    bins = np.arange (0.0 , 40.1, 0.1)           # binning
    centri = 0.5 * (bins[1:] + bins[:-1])       # calcola centri dei bin

    for k in range(6):
        L_cm = R_metri[:, k][R_metri[:, k] > 0] * 100.0 # maskera gli R non maggioridi 0
        
        conteggi, _ = np.histogram(L_cm, bins = bins)
        validi = conteggi > 0                           # maskera conteggi validi
        pesi = conteggi[validi] / conteggi[validi].sum()# normalizzazione grafico
        template_cristallo.append(((centri[validi], pesi, L_cm)))   

    return template_cristallo                           # contiene i centri i pesi dei conteggi e i conteggi in cm
                                                        # per ogni cristallo


# ==============================================================================
# BLOCCO 3A: LETTURA DEI CSV 
# ==============================================================================

def lettura_csv(percorso: str, canali: list[str] = CANALI_CRISTALLI): 
    path = Path(percorso).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"File non trovato: {path}")

    df = pandas.read_csv(path)                  # ogni colonna canale dell 'adc
    
    for c in canali:
        df[c] = pandas.to_numeric(df[c], errors = "coerce")

    return df.dropna( subset= canali ).reset_index( drop = True)



# ==============================================================================
# BLOCCO 3B: STIMA DEL CENTRO E DELLA LARGHEZZA DEL PIEDISTALLO
# ==============================================================================
rng = np.random.default_rng(42)
def stima_piedistallo(valori_adc, rng = rng, pied_muoni: bool = False):

    if pied_muoni:
        dati = valori_adc[valori_adc <= RICERCA_PED_MAX_ADC]                               # taglio per stima piedistallo 
    else:
        dati = valori_adc

    moda = int(np.bincount(dati.astype(int)).argmax())                                     # trova moda del piedistallo sui conteggi
    eventi_intorno_moda = dati[np.abs(dati - moda) <= SEMI_FINESTRA_PED].astype(float)   # intervallo intorno alla moda definito da semi_finestra

    # 2. Aggiunge un piccolo rumore uniforme (-0.5, + 0.5) per smussare i gradini discreti dell'ADC
    eventi_intorno_moda = eventi_intorno_moda + rng.uniform(-0.5, 0.5, len(eventi_intorno_moda))
    centro_pied = float(np.mean(eventi_intorno_moda))

    # sigma piedistallo
    sigma_pied = float(np.sqrt( np.mean( (eventi_intorno_moda - centro_pied)**2 )))

    return {"moda": moda,
            "centro": centro_pied,
            "sigma_pied": sigma_pied, 
            "n_eventi": len(eventi_intorno_moda)}


# ==============================================================================
# BLOCCO 4: Calcolo piedistalli dati, sottrazione piedistallo, verifica differenza tra piedistallo nelle due run
# ==============================================================================


def prepara_dati_shiftati(
                        df_muoni,
                        df_ped,  
                        canali = CANALI_CRISTALLI, 
                        PROBLEMATICI_BINS = BIN_BRUTTI, 
                        rng = rng ) -> dict:
    """Calcola i piedistalli, verifica lo shift tra i run e ricava la carica netta Q."""
    dati_canali_elaborati = {}

    for c in canali:                                           # calcola piedistallo per ogni canale 
        adc_muoni = df_muoni[c].to_numpy(dtype=float)          # conversione array numpy
        adc_ped = df_ped[c].to_numpy(dtype=float)               


        piedistallo_piedistal_run = stima_piedistallo(adc_ped, rng, pied_muoni = False)         # calcolo caratteristiche piedistallo
        piedistallo_muoni_run = stima_piedistallo(adc_muoni, rng, pied_muoni = True)

        # 2. Differenza piedistalli tra i due run 
        shift_pedestal_between_run = piedistallo_muoni_run["centro"] - piedistallo_piedistal_run["centro"]

        # 3. Shifting della carica con centro piedistallo

        adc_muoni_shifted = adc_muoni - piedistallo_muoni_run["centro"]
        adc_pied_shifted = adc_ped - piedistallo_piedistal_run["centro"]

        # maschera bin problematici dai dati grezzi
        maskera_bin_brutti_muoni =          ~np.isin(adc_muoni.astype(int), PROBLEMATICI_BINS)
        maskera_bin_brutti_piedistalli =    ~np.isin(adc_ped.astype(int), PROBLEMATICI_BINS)

        dati_canali_elaborati[c] = {
            "piedistallo_dict_piedistal_run": piedistallo_piedistal_run,
            "piedistallo_dict_muoni_run": piedistallo_muoni_run,
            "shift_run": shift_pedestal_between_run,
            "adc_piedistallo_grezzi" : adc_ped,
            "adc_piedistallo_shiftati": adc_pied_shifted,
            "adc_muoni_grezzi": adc_muoni,
            "adc_muoni_shiftati": adc_muoni_shifted,
            "maskera_bin_brutti_muoni": maskera_bin_brutti_muoni,
            "maskera_bin_brutti_piedistalli": maskera_bin_brutti_piedistalli
        }

    return dati_canali_elaborati


# ==============================================================================
# BLOCCO 5:  SOTTRAZIONE DLE PIEDISTALLO
# ==============================================================================


def prepara_hist_muoni(
                        info_canale: dict,
                        adc_maxximo = Q_HIST_MAX, 
                        adc_minimo = Q_HIST_MIN,
                        larghezza_bin = LARGHEZZA_BIN,
                        semi_finestra_norm = SEMI_FINESTRA_NORM,
                        ) -> dict:
    """Costruisce gli istogrammi allineati (senza e con sottrazione statistica)."""


    # dati shiftati dei muoni e del piedistallo
    adc_muon_shifted = info_canale["adc_muoni_shiftati"][info_canale["maskera_bin_brutti_muoni"]] # applica maskera
    adc_pied_shifted = info_canale["adc_piedistallo_shiftati"][info_canale["maskera_bin_brutti_piedistalli"]]

    # 2. Normalizzazione alpha sul nucleo centrale del piedistallo (|Q| <= 2 ADC)
    area_piedistallo_pied = np.sum(np.abs(adc_muon_shifted) <= semi_finestra_norm)          # conta quanti eventi sono nell'intorno -2/2
    area_piedistallo_muoni = max(np.sum(np.abs(adc_pied_shifted) <= semi_finestra_norm), 1)    # conta quanti eventi sono nell'intorno -2/2
    normalizzazione = float(area_piedistallo_muoni / area_piedistallo_pied)                                     # fattore norma


    # crea dati per istogramma con incertezza poissoniana
    q_min = adc_minimo * larghezza_bin
    bordi = np.arange( q_min , adc_maxximo + larghezza_bin, larghezza_bin)
    centri = 0.5 * (bordi[:-1] + bordi[1:])

    conteggi_muoni, _ = np.histogram(adc_muon_shifted,  bins = bordi) 
    conteggi_pied, _ = np.histogram(adc_pied_shifted,  bins = bordi) 


    # 4. Sottrazione bin per bin e propagazione degli errori poissoniani
    conteggi_pied_normalizzati  = conteggi_pied * normalizzazione
    conteggi_muoni_sott = conteggi_muoni - conteggi_pied_normalizzati
    
    # errori sui bin
    err_conteggi_muoni = np.sqrt(np.maximum(conteggi_muoni, 1))
    err_conteggi_muoni_sott = np.sqrt(np.maximum(conteggi_muoni, 1) + (normalizzazione ** 2) * np.maximum(conteggi_pied, 1))

    # errore piedistallo 
    sigma_pied = info_canale["piedistallo_dict_muoni_run"]["sigma_pied"]


    return {
            "centri": centri,

            "conteggi_muoni": conteggi_muoni,
            "err_conteggi_muoni": err_conteggi_muoni,

            "conteggi_muoni_sott": conteggi_muoni_sott,
            "err_conteggi_muoni_sott": err_conteggi_muoni_sott,

            "conteggi_pied_normalizzati": conteggi_pied_normalizzati,
            "normalizzazione": normalizzazione,

            "err_piedistallo_muoni": sigma_pied,
        }


# ==============================================================================
# BLOCCO 5B: SOGLIA FoM E GENERAZIONE DELLE 4 VARIANTI DI SPETTRO
# ==============================================================================

def _applica_taglio(
    centri: np.ndarray,
    conteggi: np.ndarray,
    errori: np.ndarray,
    soglia: float,
) -> dict:
    """Filtra i bin con centro >= soglia mantenendo una struttura uniforme per i fit."""
    maschera = centri >= soglia
    return {
        "centri": centri[maschera],
        "conteggi": conteggi[maschera],
        "errori": errori[maschera],
        "soglia": float(soglia),
    }

def costruisci_varianti_spettro(
    hist_muoni_preparati: dict,
    k_sigma: float = K_SIGMA,
) -> dict:
    """Calcola soglia K*sigma e soglia FoM, restituendo le 4 varianti per i fit."""
    centri = hist_muoni_preparati["centri"]
    conteggi_muoni = hist_muoni_preparati["conteggi_muoni"]
    err_conteggi_muoni = hist_muoni_preparati["err_conteggi_muoni"]
    conteggi_muoni_sott = hist_muoni_preparati["conteggi_muoni_sott"]
    err_conteggi_muoni_sott = hist_muoni_preparati["err_conteggi_muoni_sott"]
    conteggi_pied_normalizzati = hist_muoni_preparati["conteggi_pied_normalizzati"]
    sigma_pied = hist_muoni_preparati["err_piedistallo_muoni"]

    # 1. Soglia fissa a K * sigma_piedistallo
    soglia_k_sigma = float(k_sigma * sigma_pied)

    # 2. Ricerca della soglia ottimale FOM = S / sqrt(S + B)
    #    Limitiamo la scansione tra 0 e 150 ADC (regione di transizione piedistallo -> segnale)
    bin_candidati_taglio = np.where((centri > 0.0) & (centri < 250))[0] #estrae dalla tupla l'array
    valori_FOM = np.zeros(len(bin_candidati_taglio))                      # array zeri 


    for j, bin_j in enumerate(bin_candidati_taglio): # per ogni carica calcola proporzione fondo e segbnale sopra bin_j
        segnale_totale = np.sum(np.maximum(conteggi_muoni_sott[bin_j:], 0.0))
        fondo_totale = np.sum(conteggi_pied_normalizzati[bin_j:])
        denom = segnale_totale + fondo_totale
        valori_FOM[j] = segnale_totale / np.sqrt(denom) if denom > 0.0 else 0.0

    bin_best = bin_candidati_taglio[int(np.argmax(valori_FOM))]
    soglia_FOM = float(centri[bin_best])

    # 3. Costruzione delle 4 varianti con chiavi identiche per tutti i fit
    varianti = {
        "taglio_k_sigma": _applica_taglio(centri, conteggi_muoni, err_conteggi_muoni, soglia_k_sigma),
        "taglio_FOM": _applica_taglio(centri, conteggi_muoni, err_conteggi_muoni, soglia_FOM),
        "sottratto": _applica_taglio(centri, conteggi_muoni_sott, err_conteggi_muoni_sott, 4.0), # valore arvitrario non 0 che da problemi
    }
    

    return { # dizionario returned
        "soglia_k_sigma": soglia_k_sigma,
        "soglia_FOM": soglia_FOM,
        "curva_FOM": (centri[bin_candidati_taglio], valori_FOM),
        "varianti": varianti,                                      # dizionario di dizionari !
    }



# ==============================================================================
# BLOCCO 5C: MATRICE DI PROBABILITÀ CONDIZIONATA E CORRELAZIONE TRA CRISTALLI
# ==============================================================================

# reminder che matrice correlazione non ha bisogno dell'equalizzazione !!! 
# il guadagno dei cristalli/PTM si semplifica nel rapporto

def calcola_matrici_cristalli(
    dati_canali_elaborati: dict,
    varianti_spettro: dict, # dizionario che ha come indice il canale!
    tipo_soglia: str = "soglia_FOM",
) -> dict:
    """Calcola la matrice asimmetrica P(j attivo | i attivo) e la correlazione Corr(Qi, Qj)."""
    
    nomi_canali = list(dati_canali_elaborati.keys())
    n_canali = len(nomi_canali)
    n_eventi = len(dati_canali_elaborati[nomi_canali[0]]["adc_muoni_shiftati"]) # misuro lunghezza primon canale

    matrice_q = np.zeros((n_eventi, n_canali), dtype=float)                     # matrice zeri
    matrice_attivi = np.zeros((n_eventi, n_canali), dtype=float)                
    maschera_validi = np.ones(n_eventi, dtype=bool)

    for j, nome in enumerate(nomi_canali):
        adc_muoni_shiftati = dati_canali_elaborati[nome]["adc_muoni_shiftati"]
        soglia = varianti_spettro[nome][tipo_soglia]                     # varianti spettro viene calcolato nel main prima di questa funzione per ogni canale

        maschera_validi &= dati_canali_elaborati[nome]["maskera_bin_brutti_muoni"]
        matrice_q[:, j] = adc_muoni_shiftati
        matrice_attivi[:, j] = (adc_muoni_shiftati >= soglia).astype(float)

    # Teniamo solo gli eventi privi di artefatti hardware su tutti i 6 canali
    adc_puliti = matrice_q[maschera_validi]
    attivi_puliti = matrice_attivi[maschera_validi]

    # 1. Matrice asimmetrica P(j attivo | i attivo) = N(i & j) / N(i)
    #    Riga i = cristallo condizionante, Colonna j = cristallo osservato
    coincidenze = attivi_puliti.T @ attivi_puliti
    n_attivi_per_canale = np.diag(coincidenze)[:, None]
    prob_condizionata = np.divide(
        coincidenze,
        n_attivi_per_canale,
        out=np.zeros_like(coincidenze),
        where=n_attivi_per_canale > 0,
    )

    # 2. Matrice di covarianza classica E[(X - E[X])(Y - E[Y])] in ADC^2
    correlazione = np.corrcoef(adc_puliti, rowvar=False)

    return {
        "canali": nomi_canali,
        "prob_condizionata": prob_condizionata,
        "correlazione": correlazione,
        "conteggi_attivi": np.diag(coincidenze).astype(int),
        "n_eventi_validi": int(np.sum(maschera_validi)),
    }


# ==============================================================================
# BLOCCO 6: FIT EMPIRICI DEL PICCO (P1: SMOOTH MAX, P2: GAUSS+RETTA, P4: MOYAL)
# ==============================================================================

def _modello_gauss_retta(
        x: np.ndarray, 
        amp: float, 
        mu: float, 
        sigma: float, 
        m: float, 
        q: float
        ) -> np.ndarray:
    """Gaussiana + fondo lineare locale."""
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + m * x + q


def _modello_moyal(
        x: np.ndarray, 
        amp: float, 
        mu: float, 
        sigma: float
        ) -> np.ndarray:
    """Distribuzione di Moyal: il parametro mu corrisponde esattamente al picco (MPV)."""
    z = (x - mu) / sigma
    return amp * np.exp(-0.5 * (z + np.exp(-z)))



##### --------- 3 metodi di fit ------



def fit_p1_smooth_max(
    variante: dict,
    smoothing_adc: float = SMOOTHING_CONTEGGI,
    ) -> dict:
    """P1: Massimo dell'istogramma smoothed con interpolazione parabolica sub-bin."""
    centri = variante["centri"]
    conteggi = variante["conteggi"]

    if len(centri) < 5:
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "curva_fit": (centri , conteggi)}

    passo = float(centri[1] - centri[0])                # passo dell'hist considerato in [adc]
    sigma_bin = max(smoothing_adc / passo, 0.5)         # se bin larghi smothing diminuisce in proporzione

    x = centri
    y = conteggi

    # gaussian_filter1d è una funzione di scipy.ndimage che smussa un array applicando un filtro gaussiano
    y_smooth = gaussian_filter1d(conteggi.astype(float), sigma=sigma_bin, mode="nearest")
    idx_max = int(np.argmax(y_smooth))

    # Interpolazione parabolica locale sui 3 punti attorno al massimo
    if 0 < idx_max < len(x) - 1:
        y1, y2, y3 = y_smooth[idx_max - 1], y_smooth[idx_max], y_smooth[idx_max + 1]
        denom = y1 - 2.0 * y2 + y3
        delta = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        picco = float(x[idx_max] + delta * passo)
    else:
        picco = float(x[idx_max])


    err_picco = passo / np.sqrt(12)

    return {
        "picco": picco,
        "err_picco": err_picco,
        "chi2_rid": np.nan,
        "curva_fit": (x, y_smooth),
    }


def fit_p2_gauss_retta(
    variante: dict,   
# gli passo una variante delle 3 ! quindi gli passo:
# costruisci_varianti_spettro(prepara_hist_muoni(prepara_dati_shiftati(df_muoni, df_ped)[c]))["varianti"]["sottratto"]
    finestra_relativa: tuple[float, float] = FINESTRA_P2,
) -> dict:
    """P2: Fit locale con Gaussiana + retta nell'intervallo [mu0*(1-f_sx), mu0*(1+f_dx)]."""
    x = variante["centri"]
    y = variante["conteggi"]
    err = variante["errori"]

    mu0 = fit_p1_smooth_max(variante)["picco"]

    if not np.isfinite(mu0) or mu0 <= 0.0:              # qualcosa è andato storto
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "parametri": None}

    # definizione nìintervallo di fitting intorno al massimo trobvato con smoothing
    estremo_sx, estremo_dx = finestra_relativa
    x_min_fit = mu0 * (1.0 - estremo_sx)
    x_max_fit = mu0 * (1.0 + estremo_dx)
    maschera = (x >= x_min_fit) & (x <= x_max_fit)  #maskera dati fit
    x_fit, y_fit, err_fit = x[maschera], y[maschera], err[maschera]

    if len(x_fit) < 6:                                  # troppi pochi dati nel picco
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "parametri": None}

    # definizione valori iniziali fit
    amp0 = max(float(np.max(y_fit) - np.min(y_fit)), 10.0)
    sigma0 = max(0.25 * mu0, 5.0)
    q0 = max(float(np.min(y_fit)), 0.0)

    p0 = [amp0, mu0, sigma0, 0.0, q0]       # valori iniziali fit

    bounds = (                              # imporniamo valori boundary che fit puo dare
        [0.0, x_min_fit, 2.0, -np.inf, -np.inf],    
        [np.inf, x_max_fit, 150.0, np.inf, np.inf],
    )

    try:
        popt, pcov = curve_fit(
            _modello_gauss_retta,
            x_fit,
            y_fit,
            p0=p0,
            sigma=err_fit,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=10000,       # numero massimo di tentativi di valutazione della funzione            
        )
        residui = (y_fit - _modello_gauss_retta(x_fit, *popt)) / err_fit  # calcolo residui
        ndof = max(len(x_fit) - len(popt), 1)                             # gradi liberta
        chi2_rid = float(np.sum(residui ** 2) / ndof)                     # chi_quadro ridotto

        return {
            "picco": float(popt[1]),
            "err_picco": float(np.sqrt(pcov[1, 1])),
            "chi2_rid": chi2_rid,
            "parametri": popt,
            "curva_fit": (x_fit, _modello_gauss_retta(x_fit, *popt)),
        }
    except RuntimeError:
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "parametri": None}


def fit_p4_moyal(
    variante: dict,
    q_max_fit: float = Q_MAX_FIT_P4,
) -> dict:
    """P4: Fit asimmetrico con distribuzione di Moyal su tutto lo spettro sopra soglia."""
    x = variante["centri"]
    y = variante["conteggi"]
    err = variante["errori"]

    maschera = x <= q_max_fit
    x_fit, y_fit, err_fit = x[maschera], y[maschera], err[maschera]

    if len(x_fit) < 5:
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "parametri": None}

    mu0 = fit_p1_smooth_max(variante)["picco"]
    if not np.isfinite(mu0):
        mu0 = float(x_fit[np.argmax(y_fit)])

    # Il picco di Moyal vale amp * exp(-0.5) ≈ 0.6065 * amp
    amp0 = max(float(np.max(y_fit)) / 0.6065, 10.0)
    sigma0 = max(0.15 * mu0, 4.0)

    p0 = [amp0, mu0, sigma0]
    bounds = (
        [0.0, float(x_fit[0]), 1.5],
        [np.inf, q_max_fit, 150.0],
    )

    try:
        popt, pcov = curve_fit(
            _modello_moyal,
            x_fit,
            y_fit,
            p0=p0,
            sigma=err_fit,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=10000,
        )
        residui = (y_fit - _modello_moyal(x_fit, *popt)) / err_fit
        ndof = max(len(x_fit) - len(popt), 1)
        chi2_rid = float(np.sum(residui ** 2) / ndof)

        return {
            "picco": float(popt[1]),
            "err_picco": float(np.sqrt(pcov[1, 1])),
            "chi2_rid": chi2_rid,
            "parametri": popt,
            "curva_fit": (x_fit, _modello_moyal(x_fit, *popt)),
        }
    except RuntimeError:
        return {"picco": np.nan, "err_picco": np.nan, "chi2_rid": np.nan, "parametri": None}


def esegui_fit_empirici_canale(varianti_spettro_costruite: dict) -> dict:
    """Esegue P1, P2 e P4 sulle 3 varianti (taglio_k_sigma, taglio_FOM, sottratto) di un canale."""
    risultati = {}
    for nome_variante, dati_variante_applicato_taglio in varianti_spettro_costruite["varianti"].items():
        risultati[nome_variante] = {
            "P1": fit_p1_smooth_max(dati_variante_applicato_taglio),
            "P2": fit_p2_gauss_retta(dati_variante_applicato_taglio),
            "P4": fit_p4_moyal(dati_variante_applicato_taglio),
        }

    return risultati





# --------------------------------------- #
# - manca altro metto main non ho tempo - #
# --------------------------------------- #





if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--muoni", default="muon_ucd.csv"                  , help="CSV run muoni")
    parser.add_argument("--ped", default="piedistallo_dualtimer.csv"       , help="CSV run piedistallo")
    parser.add_argument("--out", default="risultati_analisi"               , help="Cartella di output")
    parser.add_argument("--log", action="store_true"                       , help="Usa scala Y logaritmica nei grafici")
    args = parser.parse_args()

    FILE_MUONI = args.muoni
    FILE_PED = args.ped
    OUT_DIR = Path(args.out)
    SCALA_LOG = args.log



    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_muoni = lettura_csv(FILE_MUONI)
    df_ped = lettura_csv(FILE_PED)


    #funzioni che analizzano dati:
    dati = prepara_dati_shiftati(df_muoni, df_ped)

    hist_canali = {c: prepara_hist_muoni(dati[c]) for c in CANALI_CRISTALLI}

    varianti_canali = {c: costruisci_varianti_spettro(hist_canali[c]) for c in CANALI_CRISTALLI}


    # fine roba interessante inizio salvataggio
    # Attiva un backend interattivo per mostrare i grafici a schermo
    if matplotlib.get_backend().lower() == "agg":
        for backend in ("QtAgg", "TkAgg", "GTK3Agg"):
            try:
                plt.switch_backend(backend)
                break
            except Exception:
                continue

    def salva_griglia_6ch(plot_fn, percorso_png, titolo_finestra="", log_y=SCALA_LOG):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        if titolo_finestra and fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(titolo_finestra)
        for ax, c in zip(axes.flat, CANALI_CRISTALLI):
            plot_fn(ax, c)
            ax.set_title(c)
            if log_y:
                ax.set_yscale("log")
                ax.set_ylim(bottom=0.5)
        plt.tight_layout()
        plt.savefig(percorso_png, dpi=150)

    # 1. Istogramma grezzo iniziale (prima di shift, tagli e sottrazioni)
    bins_grezzi = np.arange(0, 400, LARGHEZZA_BIN)
    salva_griglia_6ch(
        lambda ax, c: (
            ax.hist(dati[c]["adc_muoni_grezzi"], bins=bins_grezzi, alpha=0.6, label="Muoni"),
            ax.hist(dati[c]["adc_piedistallo_grezzi"], bins=bins_grezzi, histtype="step", label="Piedistallo"),
            ax.legend(fontsize=8),
        ),
        OUT_DIR / "00_spettri_grezzi.png",
        titolo_finestra="00 - Spettri grezzi",
    )

    # 2. Matrici 6x6 per tutte e 3 le varianti in un unico TXT
    nomi_var = ["sottratto", "taglio_FOM", "taglio_k_sigma"]
    with open(OUT_DIR / "matrici_correlazione.txt", "w") as f_mat:
        for v in nomi_var:
            soglie_v = {c: {"soglia": varianti_canali[c]["varianti"][v]["soglia"]} for c in CANALI_CRISTALLI}
            mat = calcola_matrici_cristalli(dati, soglie_v, tipo_soglia="soglia")
            f_mat.write(f"=== VARIANTE: {v} (eventi validi: {mat['n_eventi_validi']}) ===\n")
            f_mat.write("Probabilità condizionata P(col | riga):\n")
            f_mat.write(pandas.DataFrame(mat["prob_condizionata"], index=CANALI_CRISTALLI, columns=CANALI_CRISTALLI).round(3).to_string())
            f_mat.write("\n\nCorrelazione di Pearson:\n")
            f_mat.write(pandas.DataFrame(mat["correlazione"], index=CANALI_CRISTALLI, columns=CANALI_CRISTALLI).round(3).to_string())
            f_mat.write("\n\n" + "=" * 60 + "\n\n")

    # 3. Sottocartelle per variante: hist a bin pre-fit, hist con fit, risultati TXT
    for v in nomi_var:
        sub_dir = OUT_DIR / v
        sub_dir.mkdir(exist_ok=True)
        fit_v = {}

        # Spettro completo, prima di applicare qualsiasi soglia
        for c in CANALI_CRISTALLI:
            d = hist_canali[c]

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.bar(
                d["centri"],
                d["conteggi_muoni"],
                width=LARGHEZZA_BIN
            )

            ax.set_title(f"Spettro completo - Canale {c}")
            ax.set_xlabel("Carica ADC")
            ax.set_ylabel("Conteggi")
            ax.grid(alpha=0.3)

            fig.savefig(
                os.path.join(args.out, f"spettro_completo_ch{c}.png"),
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

        for c in CANALI_CRISTALLI:
            d_var = varianti_canali[c]["varianti"][v]
            fit_v[c] = {
                "P1": fit_p1_smooth_max(d_var),
                "P2": fit_p2_gauss_retta(d_var),
                "P4": fit_p4_moyal(d_var),
            }

        def disegna_hist_bin(ax, c, alpha_bar=0.45):
            d_var = varianti_canali[c]["varianti"][v]
            ax.bar(
                d_var["centri"],
                d_var["conteggi"],
                width=LARGHEZZA_BIN,
                color="steelblue",
                edgecolor="steelblue",
                linewidth=0.5,
                alpha=alpha_bar,
            )
            ax.errorbar(
                d_var["centri"],
                d_var["conteggi"],
                yerr=d_var["errori"],
                fmt="none",
                ecolor="navy",
                elinewidth=0.7,
                alpha=0.7,
            )

        # Immagine pre-fit
        salva_griglia_6ch(
            lambda ax, c: disegna_hist_bin(ax, c, alpha_bar=0.5),
            sub_dir / f"hist_prefit_{v}.png",
            titolo_finestra=f"Pre-fit - {v}",
        )

        # Immagine con fit P1, P2, P4
        def plot_con_fit(ax, c):
            disegna_hist_bin(ax, c, alpha_bar=0.3)
            for nome_p, col in [("P1", "gray"), ("P2", "red"), ("P4", "green")]:
                res = fit_v[c][nome_p]
                if "curva_fit" in res and np.isfinite(res["picco"]):
                    ax.plot(*res["curva_fit"], color=col, lw=1.6, label=f"{nome_p}: {res['picco']:.1f}")
            ax.legend(fontsize=8)

        salva_griglia_6ch(
            plot_con_fit,
            sub_dir / f"hist_fit_{v}.png",
            titolo_finestra=f"Fit P1/P2/P4 - {v}",
        )

        # File TXT risultati fit
        with open(sub_dir / f"risultati_fit_{v}.txt", "w") as f_res:
            f_res.write(f"RISULTATI FIT - VARIANTE: {v}\n\n")
            for c in CANALI_CRISTALLI:
                soglia = varianti_canali[c]["varianti"][v]["soglia"]
                f_res.write(f"--- {c} (soglia = {soglia:.2f} ADC) ---\n")
                for nome_p in ["P1", "P2", "P4"]:
                    r = fit_v[c][nome_p]
                    f_res.write(f"  {nome_p}: picco = {r['picco']:.2f} +/- {r['err_picco']:.2f} ADC | chi2_rid = {r['chi2_rid']:.2f}\n")
                f_res.write("\n")

    plt.show()
    plt.close("all")