"""
Analisi dei dati ADC dei sei cristalli Cherenkov.

Il programma confronta gli spettri acquisiti durante la presa dati con muoni, elettorni 
e quelli del piedistallo. Stima media e sigma del piedistallo per ciascun
canale, calcola le soglie di selezione (k-sigma e FOM) e identifica gli
eventi in coincidenza tra i sei cristalli.

Permette inoltre di applicare un taglio sulla carica totale, calcolata dopo
la sottrazione del piedistallo e considerando i cristalli scelti, e di
visualizzare gli spettri degli eventi selezionati.

Utilizzo:
        python electron_finder.py --muoni electron_uc_c1_c5_d_bar_p.csv  --ped piedistallo_dualtimer.csv  --bin 10 --k 20 --log

Opzioni principali:
    --muoni   File CSV dei dati acquisiti con muoni.
    --ped     File CSV dei dati di piedistallo.
    --out     Cartella di output.
    --k       Moltiplicatore sigma per la soglia k-sigma.
    --bin     Larghezza dei bin degli istogrammi.
    --log     Visualizzazione degli istogrammi in scala logaritmica.
"""

import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
# matplotlib.use("Agg")  # salva i PNG senza aprire finestre
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

CANALI_ADC = ["ch_2", "ch_3" ,"ch_4" ,"ch_6", "ch_7", "ch_8", "ch_9", "ch_10", "ch_11", "ch_12"]  # stessa numerazione del Monte Carlo
NOMI_CRISTALLI = ["c2_d", "c3_d", "c4_d", "c6_d",  "c1", "c2", "c3", "c4", "c5", "c6"]  # stessa numerazione del Monte Carlo
SEMI_LARGHEZZA_NORM = {            # semi-larghezza [ADC] della zona di normalizzazione alpha
    "ch_2":  3,
    "ch_3":  3,
    "ch_4":  3,
    "ch_6":  3,
    "ch_7":  3,
    "ch_8":  3,
    "ch_9":  3,
    "ch_10": 3, 
    "ch_11": 3,
    "ch_12": 3
}

NUM_REPLICHE_BOOTSTRAP = 200       # repliche bootstrap per l'errore sul picco
SEMI_LARGHEZZA_NUCLEO = {          # semi-larghezza [ADC] attorno alla moda per stimare centro e sigma del piedistallo
    "ch_2":  3,
    "ch_3":  3,
    "ch_4":  3,
    "ch_6":  3,
    "ch_7":  3,
    "ch_8":  3,
    "ch_9":  3,
    "ch_10": 3, 
    "ch_11": 3,
    "ch_12": 3
}

generatore_casuale = np.random.default_rng(1)
warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanstd su repliche tutte nan (es. ch_12)


def leggi_csv(percorso_csv):
    """Legge il CSV e scarta eventuali righe incomplete."""

    # Carica timestamp e canali dei 6 cristalli
    tabella_dati = pd.read_csv(percorso_csv)[["time_s"] + CANALI_ADC].dropna()

    return tabella_dati.reset_index(drop=True)

def intorno_piedistallo(valori_adc, semi_larghezza_nucleo):
    """Centro e sigma del piedistallo: media e RMS degli eventi entro +-SEM_LARGHEZZA_NUCLEO ADC dalla moda."""
    # Individua il codice ADC piu' frequente (moda) come prima stima del piedistallo
    valori_unici, conteggi_valori = np.unique(np.round(valori_adc), return_counts=True)
    valore_moda = valori_unici[conteggi_valori.argmax()]
    # Isola il nucleo centrale attorno alla moda per evitare la coda dei segnali muonici
    eventi_nel_nucleo = valori_adc[np.abs(valori_adc - valore_moda) <= semi_larghezza_nucleo]
    return eventi_nel_nucleo.mean(), eventi_nel_nucleo.std()



def main(a):
    # Prepara cartella di output,  
    cartella_output = Path(a.out); cartella_output.mkdir(parents=True, exist_ok=True)
    # leggo file muoni e file piedistallo, scartando eventi con codici ADC difettosi
    dati_muoni =  leggi_csv(a.muoni)
    dati_piedistallo = leggi_csv(a.ped)

    # Definizione binning
    bordi_bin = np.arange(-100, 1023 + a.bin, a.bin)
    centri_bin = 0.5 * (bordi_bin[1:] + bordi_bin[:-1])

    # istogramma muoni e piedistallo

    fig, assi = plt.subplots(5, 2, figsize=(15, 12))
    for canale, nome, ax in zip(CANALI_ADC, NOMI_CRISTALLI, assi.flat):

        hist_muoni = np.histogram(dati_muoni[canale], bordi_bin)[0]
        hist_piedistallo = np.histogram(dati_piedistallo[canale], bordi_bin)[0]

        ax.step(centri_bin, hist_muoni, where="mid", label="Muoni")
        # ax.step(centri_bin, hist_piedistallo, where="mid", label="Piedistallo")
        ax.set_title(nome)
        if a.log:
            ax.set_yscale("log")
        ax.legend()

    plt.tight_layout()



    # taglio e ...

    # immagine 2
    fig1, assi1 = plt.subplots(5, 2, figsize=(15, 12))
    fig2, assi2 = plt.subplots(5, 2, figsize=(15, 12))

    # griglia di scansione soglie
    soglie_scansione_fom = np.arange(1, 150, 0.5)  # possibili soglie FOM [ADC]; 

    # matrice coincidenze
    N = len(CANALI_ADC)
    matrice_eventi = np.zeros((len(dati_muoni), N), dtype=bool)
    media_piedistalli = np.zeros(N)
    sigma_piedistalli = np.zeros(N)

    for indice, (canale, nome, ax1, ax2) in enumerate(zip(CANALI_ADC, NOMI_CRISTALLI, assi1.flat, assi2.flat)):

        valori_adc_muoni = dati_muoni[canale].to_numpy(float)
        valori_adc_piedistallo = dati_piedistallo[canale].to_numpy(float)

        media_pied, sigma_pied = intorno_piedistallo(valori_adc_piedistallo, SEMI_LARGHEZZA_NUCLEO[canale])

        media_piedistalli[indice] = media_pied
        sigma_piedistalli[indice] = sigma_pied

        valori_adc_mioni_shitf = valori_adc_muoni - media_pied
        valori_adc_piedistallo_shift = valori_adc_piedistallo - media_pied

        fattore_norm = np.sum(np.abs(valori_adc_mioni_shitf) <= SEMI_LARGHEZZA_NORM[canale]) / np.sum(np.abs(valori_adc_piedistallo_shift) <= SEMI_LARGHEZZA_NORM[canale])

        hist_muoni = np.histogram(valori_adc_mioni_shitf , bordi_bin)[0]
        hist_piedistallo = np.histogram(valori_adc_piedistallo_shift , bordi_bin)[0]


        # SOGLIE :

        # k_sigma
        soglia_k_sigma = a.k * sigma_pied
        # FOM
        eventi_osservati_sopra_t = np.array([np.sum(valori_adc_mioni_shitf > t) for t in soglie_scansione_fom])
        fondo_stimato_sopra_t = fattore_norm * np.array([np.sum(valori_adc_piedistallo_shift > t) for t in soglie_scansione_fom])
        curva_fom = (eventi_osservati_sopra_t - fondo_stimato_sopra_t) / np.sqrt(np.maximum(eventi_osservati_sopra_t, 1))
        indice_max_fom = np.argmax(curva_fom)
        soglia_ottimale_fom = soglie_scansione_fom[indice_max_fom]
        # sottrrazione
        if a.log:
            hist_muoni_sottratto = np.maximum(hist_muoni - hist_piedistallo * fattore_norm, 0)
        else:
            hist_muoni_sottratto = hist_muoni - hist_piedistallo * fattore_norm

        # matrice coincidenze
        
        matrice_eventi[:, indice] = valori_adc_mioni_shitf > soglia_k_sigma # più conservativa




        ax1.step(centri_bin, hist_muoni,  where="mid", label="Muoni")
        ax1.step(centri_bin, hist_piedistallo,color="black", where="mid", label="Piedistallo")
        ax1.axvline(soglia_k_sigma, color="red", linestyle="--", label="Taglio k_sigma")
        ax1.axvline(soglia_ottimale_fom, color="green", linestyle="--", label="Taglio FOM")
        ax1.set_title(nome)
        if a.log:
            ax1.set_yscale("log")
        ax1.legend()


        ax2.step(centri_bin, hist_muoni_sottratto, where="mid", label="Muoni")
        ax2.step(centri_bin, hist_piedistallo * fattore_norm, where="mid", label="Piedistallo")
        ax2.set_title(nome + "  sottrazione del piedistallo")
        if a.log:
            ax2.set_yscale("log")
        ax2.legend()



    coincidenze = (
    matrice_eventi[:, 0]
    # matrice_eventi[:, 6] &
    # matrice_eventi[:, 1] &
    # matrice_eventi[:, 2] &
    # matrice_eventi[:, 3] &
    # matrice_eventi[:, 4] &
    # matrice_eventi[:, 5]
    )
    eventi_selezionati = np.where(coincidenze)[0]


    # Cariche corrette per il piedistallo
    cariche_shiftate = dati_muoni[CANALI_ADC].to_numpy(dtype=float) - media_piedistalli

    # Carica totale corretta
    carica_totale = np.sum(cariche_shiftate[:, 1:], axis=1)


    # Selezione: tutti e 6 i cristalli accesi e carica totale > 500
    mask_eventi_selezionati_carica = (
        coincidenze &
        # (carica_totale > 1000 ) & 
        (cariche_shiftate[:, 0] > 100)
    )
    eventi_selezionati_carica = np.where(mask_eventi_selezionati_carica)[0]
    print("Numero di eventi totali:", len(dati_muoni))
    print("Numero di eventi in coincidenza:", len(eventi_selezionati))
    print("Numero di eventi in coincidenza e carica :", len(eventi_selezionati_carica))

    for i in range(1, N):
        print(f"Eventi su c{i} quando c0 > 100 ADC:",
            np.sum((cariche_shiftate[:, 0] > 100) & matrice_eventi[:, i]))

    dati_muoni_coincidenze = dati_muoni.iloc[mask_eventi_selezionati_carica].copy()

    fig3, assi3 = plt.subplots(5, 2, figsize=(15, 12))

    for canale, nome, ax3 in zip(CANALI_ADC, NOMI_CRISTALLI, assi3.flat):

        valori = dati_muoni_coincidenze[canale].to_numpy(float)
        hist_piedistallo = np.histogram(dati_piedistallo[canale], bordi_bin)[0]

        ax3.hist(valori, bins=bordi_bin)
        ax3.step(centri_bin, hist_piedistallo, where="mid", label="Piedistallo")
        ax3.set_title(nome + " - coincidenze")
        ax3.set_xlabel("ADC")
        ax3.set_ylabel("Conteggi")
        ax3.legend()

        if a.log:
            ax3.set_yscale("log")

    plt.tight_layout()

    matrice_prob = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            if matrice_eventi[:, i].sum() > 0:
                matrice_prob[i, j] = np.mean(matrice_eventi[matrice_eventi[:, i], j])

    print(np.round(matrice_prob, 3))

    
    plt.show(block=False)
    plt.pause(0.1)
    input("Premi INVIO per terminare...")


if __name__ == "__main__":
    # Definizione degli argomenti da riga di comando con relativi valori predefiniti
    parser = argparse.ArgumentParser(description="Spettro muoni: piedistallo, tagli, sottrazione, matrici")
    parser.add_argument("--muoni", default="muon_ucd.csv", help="CSV run muoni")
    parser.add_argument("--ped", default="piedistalllo.csv", help="CSV run piedistallo")
    parser.add_argument("--out", default="risultati", help="cartella di output")
    parser.add_argument("--k", type=float, default=10, help="taglio a k sigma del piedistallo")
    parser.add_argument("--bin", type=float, default=1, help="larghezza bin degli spettri [ADC]")
    parser.add_argument("--smooth", type=float, default=6, help="sigma del filtro di smoothing [ADC]")
    parser.add_argument("--finestra", type=int, default=51, help="mediana mobile sul piedistallo (eventi); 1 = spenta")
    parser.add_argument("--log", action="store_true", help="scala y logaritmica negli spettri")
    main(parser.parse_args())