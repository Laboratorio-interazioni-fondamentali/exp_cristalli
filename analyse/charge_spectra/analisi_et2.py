"""
ANALISI SPETTRO MUONI - array Cherenkov SF57 (versione corta)

USO:
  python muoni_semplice.py --muoni muon_ucd.csv --ped piedistalllo.csv --out risultati --k 10 --log
  (tutte le opzioni sono facoltative: senza argomenti usa i default in fondo al file)

- regolare SEMI_LARGHEZZA_NUCLEO in base a larghezza piedistalli dei canali
- 





1. Piedistallo: Q = ADC - centro. Il centro si prende dal run muoni stesso (il piedistallo
     si sposta di qualche conteggio tra un run e l'altro); la larghezza sigma e' l'RMS del
     nucleo (|ADC - moda| <= SEMI_LARGHEZZA_NUCLEO[canale]). 
     Nel run piedistallo la linea di base puo' derivare nel tempo: la tolgo con una mediana mobile.
2. Separazione S / B, tre modi:
     A) taglio fisso   Q > k*sigma
     B) taglio ottimo  Q > t*, con t* che massimizza FOM = S/sqrt(S+B)
        (lez. 16: e' la soglia che minimizza la varianza della stima del rate di segnale).
        B(t) = alpha * N_ped(Q>t),  S+B = N_osservati(Q>t)  ->  S = N_oss - B
     C) sottrazione statistica bin per bin: h_mu(Q) - alpha * h_ped(Q).
     alpha = N_mu / N_ped contati entrambi nel nucleo del piedistallo (|Q| <= W_NORM),
     dove c'e' solo rumore: riscala il run piedistallo al numero di eventi "vuoti" del run muoni.
3. Picco: spettro lisciato con un filtro gaussiano, poi il picco piu' prominente
     (find_peaks). Errore statistico: bootstrap poissoniano dei bin dell'istogramma. 
4. Matrici 6x6 (per il confronto col Monte Carlo):
     P(j | i) = N(i e j colpiti) / N(i colpito), con "colpito" = Q > soglia;
     correlazione di Pearson tra le cariche Q dei canali.

OUTPUT (nella cartella --out): 01_piedistallo.png, 02_deriva_piedistallo.png, 03_fom.png,
  04_spettri.png, risultati.txt (tabella per canale), matrici.txt


Osservazioni autore:
# I valori negativi sono dovuti a fluttuazioni statistiche:
# in alcuni bin il fondo stimato supera i conteggi del run muoni.
# Vengono mantenuti per non alterare la distribuzione sottratta.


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

CANALI_ADC = [f"ch_{i}" for i in range(7, 13)]
NOMI_CRISTALLI = ["c1", "c2", "c3", "c4", "c5", "c6"]  # stessa numerazione del Monte Carlo
CODICI_ADC_DIFETTOSI = [116, 117]  # codici ADC difettosi (spesso su piu' canali nello stesso evento)
SOGLIA_SATURAZIONE_ADC = 1023      # sopra: saturazione (fondo scala 1023), escluso dagli spettri
SEMI_LARGHEZZA_NORM = {            # semi-larghezza [ADC] della zona di normalizzazione alpha
    "ch_7":  3,
    "ch_8":  3,
    "ch_9":  3, 
    "ch_10": 3,
    "ch_11": 3,
    "ch_12": 3,
}

NUM_REPLICHE_BOOTSTRAP = 200       # repliche bootstrap per l'errore sul picco
SEMI_LARGHEZZA_NUCLEO = {          # semi-larghezza [ADC] attorno alla moda per stimare centro e sigma del piedistallo
    "ch_7":  3,
    "ch_8":  3,
    "ch_9":  3, 
    "ch_10": 3,
    "ch_11": 3,
    "ch_12": 3,
}


generatore_casuale = np.random.default_rng(1)
warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanstd su repliche tutte nan (es. ch_12)


def leggi_csv(percorso_csv):
    """Legge il CSV e scarta gli eventi con codici difettosi su 2 o piu' canali insieme:
    sono glitch dell'elettronica, non cariche vere."""
    # Carica solo timestamp e canali dei 6 cristalli rimuovendo eventuali righe incomplete
    tabella_dati = pd.read_csv(percorso_csv)[["time_s"] + CANALI_ADC].dropna()
    # Conta per ogni riga quanti canali hanno un codice difettoso e tiene solo eventi con meno di 2 glitch
    return tabella_dati[tabella_dati[CANALI_ADC].isin(CODICI_ADC_DIFETTOSI).sum(axis=1) < 2].reset_index(drop=True)


def istogramma_muoni(valori_adc, centro_piedistallo, bordi_bin):
    """Istogramma di Q = ADC - centro costruito dai conteggi per codice ADC. Nei codici difettosi
    restano eventi spuri: li sostituisco con la media dei 2+2 codici vicini (niente picco, niente buco)."""
    # Conta le occorrenze di ogni singolo codice intero dell'ADC (0..1023)
    conteggi_per_codice = np.bincount(valori_adc.astype(int), minlength=1024).astype(float)

    # Sostituisce i conteggi nei bin difettosi con la media dei due codici precedenti e due successivi
    codice_min, codice_max = min(CODICI_ADC_DIFETTOSI), max(CODICI_ADC_DIFETTOSI)
    conteggi_per_codice[codice_min:codice_max + 1] = conteggi_per_codice[[codice_min - 2, codice_min - 1, codice_max + 1, codice_max + 2]].mean()

    # Proietta i codici ADC sottratti dal piedistallo nei bin finali, escludendo eventi saturati
    codici_adc = np.arange(len(conteggi_per_codice))            #   = 1024
    return np.histogram(codici_adc - centro_piedistallo, bordi_bin, weights=conteggi_per_codice * (codici_adc < SOGLIA_SATURAZIONE_ADC))[0]


def Intorno_piedistallo(valori_adc, semilarghezza_nucleo):
    """Centro e sigma del piedistallo: media e RMS degli eventi entro +-SEM_LARGHEZZA_NUCLEO ADC dalla moda."""
    # Individua il codice ADC piu' frequente (moda) come prima stima del piedistallo
    valori_unici, conteggi_valori = np.unique(np.round(valori_adc), return_counts=True)
    valore_moda = valori_unici[conteggi_valori.argmax()]

    # Isola il nucleo centrale attorno alla moda per evitare la coda dei segnali muonici
    eventi_nel_nucleo = valori_adc[np.abs(valori_adc - valore_moda) <= semilarghezza_nucleo]
    return eventi_nel_nucleo.mean(), eventi_nel_nucleo.std()


def shift_0_piedistallo(valori_adc, finestra_mediana, semilarghezza_nucleo): #  -----------   (¯_¯)   FIGHISSIMO  (¯_¯)   -------------- #
    """Carica del run piedistallo: toglie la deriva lenta con una mediana mobile su
    `finestra` eventi consecutivi (gli eventi rari della coda non spostano la mediana)."""
    # Sottrae l'andamento lento della baseline calcolato tramite mediana mobile centrata
    # Per ogni evento calcola la mediana della finestra scorrevole intorno ad esso (ignora i picchi isolati,
    # segue solo la deriva lenta) e la sottrae all'evento stesso, riallineando la baseline senza alterare il rumore
    if finestra_mediana > 1: # calcola la mediana su una finestra di eventi, e sottrae finestra per finestra a valori_adc. porta gia a 0 circa piedistallo
        valori_adc = valori_adc - pd.Series(valori_adc).rolling(finestra_mediana, center=True, min_periods=1).median().to_numpy()
    # Centra definitivamente la distribuzione sullo zero usando il nucleo residuo
    return valori_adc - Intorno_piedistallo(valori_adc, semilarghezza_nucleo)[0]


def numero_eventi_sopra(cariche, soglie):
    """Numero di eventi con Q > t, per ogni soglia dell'array t."""
    # Ordina le cariche e usa ricerca binaria per contare rapidamente gli eventi sopra ogni soglia
    return len(cariche) - np.searchsorted(np.sort(cariche), soglie, side="right")


def trova_picco(centri_bin, conteggi_bin, soglia_carica_minima, larghezza_smoothing):
    """Liscia lo spettro sopra q_min e restituisce il picco piu' prominente (nan se non c'e' un
    massimo locale alto almeno il 3% del massimo), raffinato con una parabola sui 3 bin attorno."""
    # Applica il taglio inferiore e liscia i conteggi con un filtro gaussiano
    maschera_sopra_soglia = centri_bin > soglia_carica_minima
    centri_filtrati, spettro_lisciato = centri_bin[maschera_sopra_soglia], gaussian_filter1d(conteggi_bin[maschera_sopra_soglia].astype(float), larghezza_smoothing / (centri_bin[1] - centri_bin[0]), mode="nearest")

    # Cerca massimi locali con prominenza almeno pari al 3% del massimo dello spettro lisciato
    indici_picchi, proprieta_picchi = find_peaks(spettro_lisciato, prominence=0.03 * spettro_lisciato.max())
    if len(indici_picchi) == 0:
        return np.nan, centri_filtrati, spettro_lisciato
    
    # Seleziona il picco piu' prominente e ne raffina la posizione con interpolazione parabolica a 3 punti
    indice_principale = indici_picchi[np.argmax(proprieta_picchi["prominences"])]
    valore_sx, valore_centro, valore_dx = spettro_lisciato[indice_principale - 1:indice_principale + 2] # valore del picco e dei due vicini a sx e dx

    # parabola che trova centro dei 3 punti, formula analitica centro parabola con 3 punti:
    centro_parabola = centri_filtrati[indice_principale] + 0.5 * (valore_sx - valore_dx) / (valore_sx - 2 * valore_centro + valore_dx) * (centri_filtrati[1] - centri_filtrati[0])

    return centro_parabola, centri_filtrati, spettro_lisciato


def picco_bootstrap(centri_bin, hist_muoni, hist_piedistallo, fattore_alpha, soglia_carica_minima, larghezza_smoothing):
    """Picco dello spettro h_mu - alpha*h_ped (alpha=0: niente sottrazione) e sua dev. std.
    sulle repliche in cui ogni bin e' estratto da una Poisson con media il contenuto osservato."""
    # Genera repliche sintetizzando conteggi poissoniani bin per bin e ricalcola ogni volta il picco
    picchi_bootstrap = [trova_picco(centri_bin, generatore_casuale.poisson(hist_muoni) - fattore_alpha * generatore_casuale.poisson(hist_piedistallo), soglia_carica_minima, larghezza_smoothing)[0]
                        for _ in range(NUM_REPLICHE_BOOTSTRAP)]
    
    # Restituisce il picco nominale sui dati originali e la deviazione standard sulle repliche bootstrap
    dev_std_picco = np.nanstd(picchi_bootstrap)
    picco = trova_picco(centri_bin, hist_muoni - fattore_alpha * hist_piedistallo, soglia_carica_minima, larghezza_smoothing)[0]
    return picco , dev_std_picco


def matrici(matrice_cariche, soglie_canali):
    """P(j|i) con errore binomiale e correlazione di Pearson; Q ha forma (eventi, canali)."""
    # Costruisce la matrice binaria (1 = cristallo colpito sopra soglia, 0 = non colpito)
    matrice_colpiti = (matrice_cariche > soglie_canali).astype(int)

    # Calcola le coincidenze a coppie tramite prodotto matriciale e ricava P(j|i) = N(i & j) / N(i)
    conteggi_coincidenze = matrice_colpiti.T @ matrice_colpiti                      # n_ij[i, j] = eventi con i e j entrambi colpiti
    conteggi_singolo_canale = np.diag(conteggi_coincidenze)[:, None]                # eventi con i colpito (riga = condizione)
    prob_condizionata = conteggi_coincidenze / conteggi_singolo_canale

    eventi_selezionati = np.any(matrice_colpiti == 1, axis=1)
    correlazione = np.corrcoef(matrice_cariche[eventi_selezionati], rowvar=False)

    return prob_condizionata, np.sqrt(prob_condizionata * (1 - prob_condizionata) / conteggi_singolo_canale), correlazione

def main(a):
    # Prepara cartella di output,  
    cartella_output = Path(a.out); cartella_output.mkdir(parents=True, exist_ok=True)
    dati_muoni, dati_piedistallo = leggi_csv(a.muoni), leggi_csv(a.ped)

    # carica i dataset e definisce binning
    bordi_bin = np.arange(-10, SOGLIA_SATURAZIONE_ADC + a.bin, a.bin)
    centri_bin = 0.5 * (bordi_bin[1:] + bordi_bin[:-1])

    # griglia di scansione soglie
    soglie_scansione_fom = np.arange(1, 150, 0.5)  # possibili soglie FOM [ADC]; 
    righe_tabella, cariche_muoni_per_canale, risultati_per_canale = [], {}, {}

    for canale, nome_cristallo in zip(CANALI_ADC, NOMI_CRISTALLI):
        # 1. Calibrazione piedistallo dal run muoni, 
        valori_adc_muoni = dati_muoni[canale].to_numpy(float)
        centro_piedistallo, sigma_piedistallo = Intorno_piedistallo(valori_adc_muoni, SEMI_LARGHEZZA_NUCLEO[canale])           # valori piedistallo calcolati con run con muoni
        # sottrazione deriva sul run piedistallo 
        carica_netta_tutti = valori_adc_muoni - centro_piedistallo
        carica_netta_muoni = carica_netta_tutti[valori_adc_muoni < SOGLIA_SATURAZIONE_ADC]  # spettro senza saturazione overflow
        carica_netta_piedistallo = shift_0_piedistallo(dati_piedistallo[canale].to_numpy(float), a.finestra, SEMI_LARGHEZZA_NUCLEO[canale])
        # calcolo fattore alpha rapporto area piedistallo
        fattore_alpha = np.sum(np.abs(carica_netta_muoni) <= SEMI_LARGHEZZA_NORM[canale]) / np.sum(np.abs(carica_netta_piedistallo) <= SEMI_LARGHEZZA_NORM[canale])

        # A) taglio k*sigma: quanti eventi di solo rumore passano (B) e quanto segnale resta (S)
        soglia_k_sigma = a.k * sigma_piedistallo
        fondo_sopra_k = fattore_alpha * numero_eventi_sopra(carica_netta_piedistallo, soglia_k_sigma)
        segnale_sopra_k = numero_eventi_sopra(carica_netta_muoni, soglia_k_sigma) - fondo_sopra_k

        # B) scansione della soglia e FOM = S / sqrt(S+B)
        eventi_osservati_sopra_t = numero_eventi_sopra(carica_netta_muoni, soglie_scansione_fom) # somma segnale e fondo
        fondo_stimato_sopra_t = fattore_alpha * numero_eventi_sopra(carica_netta_piedistallo, soglie_scansione_fom)

        curva_fom = (eventi_osservati_sopra_t - fondo_stimato_sopra_t) / np.sqrt(np.maximum(eventi_osservati_sopra_t, 1))

        indice_max_fom = np.argmax(curva_fom)
        soglia_ottimale_fom = soglie_scansione_fom[indice_max_fom]

        # C) istogrammi e sottrazione statistica (errore: sqrt(h_mu + alpha^2 h_ped))
        istogramma_mu = istogramma_muoni(valori_adc_muoni, centro_piedistallo, bordi_bin)
        istogramma_ped = np.histogram(carica_netta_piedistallo, bordi_bin)[0]

        # Stima del picco e dell'errore statistico bootstrap per ciascuno dei 3 metodi
        picco_taglio_k = picco_bootstrap(centri_bin, istogramma_mu, istogramma_ped, 0, soglia_k_sigma, a.smooth)
        picco_taglio_fom = picco_bootstrap(centri_bin, istogramma_mu, istogramma_ped, 0, soglia_ottimale_fom, a.smooth)
        picco_sottratto = picco_bootstrap(centri_bin, istogramma_mu, istogramma_ped, fattore_alpha, 2 * a.bin, a.smooth)
        cariche_sopra_fom = carica_netta_muoni[carica_netta_muoni > soglia_ottimale_fom]

        # Salvataggio risultati del canale per grafici, matrici e tabella riassuntiva
        cariche_muoni_per_canale[canale] = carica_netta_tutti
        risultati_per_canale[canale] = dict(q_mu=carica_netta_muoni, q_ped=carica_netta_piedistallo, alpha=fattore_alpha, h_mu=istogramma_mu, h_ped=istogramma_ped,
                                            t_k=soglia_k_sigma, t_fom=soglia_ottimale_fom, fom=curva_fom, p=(picco_taglio_k[0], picco_taglio_fom[0], picco_sottratto[0]))
        righe_tabella.append({"canale": canale,
                              "cristallo": nome_cristallo,
                              "centro ped (run muoni)": centro_piedistallo,
                              "sigma ped (run muoni)": sigma_piedistallo,
                              "centro ped (run ped, moda)": np.bincount(dati_piedistallo[canale].astype(int)).argmax(),
                              "sigma ped (run ped, deriva tolta)": carica_netta_piedistallo[np.abs(carica_netta_piedistallo) <= SEMI_LARGHEZZA_NUCLEO[canale]].std(),
                              "alpha": fattore_alpha,
                              "soglia k*sigma": soglia_k_sigma, "B sopra k*sigma": fondo_sopra_k, "S sopra k*sigma": segnale_sopra_k,
                              "soglia FOM": soglia_ottimale_fom, "FOM max": curva_fom[indice_max_fom], "B sopra FOM": fondo_stimato_sopra_t[indice_max_fom], "S sopra FOM": eventi_osservati_sopra_t[indice_max_fom] - fondo_stimato_sopra_t[indice_max_fom],
                              "picco taglio k*sigma": picco_taglio_k[0], "  err": picco_taglio_k[1],
                              "picco taglio FOM": picco_taglio_fom[0], "  err ": picco_taglio_fom[1],
                              "picco sottratto": picco_sottratto[0], "  err  ": picco_sottratto[1],
                              "mediana sopra FOM": np.median(cariche_sopra_fom), "  err   ": 1.2533 * cariche_sopra_fom.std() / np.sqrt(len(cariche_sopra_fom))})

    # Formatta, stampa a schermo e salva su file la tabella riassuntiva per canale
    tabella_riassuntiva = pd.DataFrame(righe_tabella).set_index("canale").T
    testo_risultati = (f"File muoni: {a.muoni} ({len(dati_muoni)} eventi)   File piedistallo: {a.ped} ({len(dati_piedistallo)} eventi)\n"
                       f"k = {a.k}, bin = {a.bin} ADC, smoothing = {a.smooth} ADC, mediana mobile = {a.finestra} eventi\n"
                       "Cariche in ADC rispetto al centro del piedistallo; B, S = numero di eventi.\n\n"
                       + tabella_riassuntiva.to_string(float_format=lambda v: f"{v:.2f}"))
    (cartella_output / "risultati.txt").write_text(testo_risultati + "\n"); print(testo_risultati)

    # ---- matrici 6x6, una volta per ciascuna definizione di "colpito" ----
    matrice_cariche_canali = np.column_stack([cariche_muoni_per_canale[canale] for canale in CANALI_ADC])
    etichette_canali = [f"{nome}" for nome in NOMI_CRISTALLI]
    formatta_matrice = lambda m: pd.DataFrame(m, index=etichette_canali, columns=etichette_canali).round(3).to_string()
    with open(cartella_output / "matrici.txt", "w") as file_matrici:

        for nome_soglia, chiave_soglia in [("taglio k*sigma", "t_k"), ("taglio FOM", "t_fom")]:
            prob_cond, err_prob_cond, corr_pearson = matrici(matrice_cariche_canali, np.array([risultati_per_canale[canale][chiave_soglia] for canale in CANALI_ADC]))
            file_matrici.write(
                f"=== {nome_soglia} ===\n"
                f"P(colonna | riga):\n{formatta_matrice(prob_cond)}\n\n"
                f"Errore binomiale su P:\n{formatta_matrice(err_prob_cond)}\n\n"
                f"Correlazione di Pearson dopo il taglio:\n{formatta_matrice(corr_pearson)}\n\n"
            )

    # ---- grafici ----
    def griglia(funzione_disegno, nome_file, scala_log=False):
        # Crea una griglia 2x3 con un pannello per ciascuno dei 6 cristalli e salva in PNG
        figura, assi = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
        for asse, canale, nome_cristallo in zip(assi.flat, CANALI_ADC, NOMI_CRISTALLI):

            funzione_disegno(asse, canale, risultati_per_canale[canale]); asse.set_title(f"{canale} ({nome_cristallo})")
            if scala_log:
                asse.set_yscale("log"); asse.set_ylim(bottom=0.5)

        for asse in assi[-1]: asse.set_xlabel("Q = ADC - piedistallo [ADC]")
        assi.flat[0].legend(fontsize=8)
        figura.tight_layout(); figura.savefig(cartella_output / nome_file, dpi=130); 



    def zoom_piedistallo(asse, canale, ris_canale):          # forma del rumore: run muoni vs run piedistallo riscalato
        # Confronta la coda del piedistallo riscalato con i dati muoni e mostra le due soglie di taglio
        bin_zoom = np.arange(-6.25, 1000, 1.0)
        asse.hist(ris_canale["q_mu"], bin_zoom, histtype="step", color="k", label="run muoni")
        asse.hist(ris_canale["q_ped"], bin_zoom, weights=np.full(len(ris_canale["q_ped"]), ris_canale["alpha"]),
                  histtype="step", color="tab:orange", label="piedistallo x alpha")
        asse.axvline(ris_canale["t_k"], ls="--", color="tab:blue", label="k*sigma")
        asse.axvline(ris_canale["t_fom"], ls=":", color="tab:green", label="soglia FOM")
        asse.set_ylabel("eventi / ADC")
    griglia(zoom_piedistallo, "01_piedistallo.png", scala_log=True)

    def spettri(asse, canale, ris_canale):
        # Disegna gli istogrammi grezzi, il fondo riscalato, lo spettro sottratto e le 3 curve lisciate coi picchi
        spettro_sottratto = ris_canale["h_mu"] - ris_canale["alpha"] * ris_canale["h_ped"]

        # Copia usata esclusivamente per il grafico in scala logaritmica
        spettro_sottratto_plot = spettro_sottratto.copy()

        if a.log:
            spettro_sottratto_plot = np.maximum(0.5, spettro_sottratto_plot)

        errore_sottratto = np.sqrt(ris_canale["h_mu"] + ris_canale["alpha"] ** 2 * ris_canale["h_ped"])
        asse.stairs(ris_canale["h_mu"], bordi_bin, color="0.6", label="run muoni")
        asse.stairs(ris_canale["alpha"] * ris_canale["h_ped"], bordi_bin, color="tab:orange", label="piedistallo x alpha")
        asse.errorbar(centri_bin, spettro_sottratto_plot, errore_sottratto, fmt=".", ms=2, lw=0.5, color="k", label="sottratto")
        for (nome_metodo, soglia_min, istogramma_corrente, colore), valore_picco in zip([("k*sigma", ris_canale["t_k"], ris_canale["h_mu"], "tab:blue"),
                                                                                        ("FOM", ris_canale["t_fom"], ris_canale["h_mu"], "tab:green"),
                                                                                        ("sottratto", 2 * a.bin, spettro_sottratto, "tab:red")], ris_canale["p"]):
            _, x_liscio, y_liscio = trova_picco(centri_bin, istogramma_corrente, soglia_min, a.smooth)
            asse.plot(x_liscio, y_liscio, color=colore, lw=1.5, label=f"liscio {nome_metodo}: picco {valore_picco:.0f}")
            if np.isfinite(valore_picco): asse.axvline(valore_picco, color=colore, lw=0.8)
        asse.set_xlim(-50, 1023); asse.set_ylabel(f"eventi / {a.bin:g} ADC")
        if not a.log: asse.set_ylim(min(0, spettro_sottratto[centri_bin > 2 * a.bin].min()) * 1.1, 1.3 * spettro_sottratto[centri_bin > 2 * a.bin].max())
        asse.legend(fontsize=7)
    griglia(spettri, "04_spettri.png", scala_log=a.log)

    figura_fom, asse_fom = plt.subplots(figsize=(8, 5))     # curve FOM(t), un colore per canale
    # Traccia la curva della Figure of Merit al variare della soglia t evidenziando il massimo per ciascun canale
    for canale in CANALI_ADC:
        linea, = asse_fom.plot(soglie_scansione_fom, risultati_per_canale[canale]["fom"], label=canale)
        asse_fom.plot(risultati_per_canale[canale]["t_fom"], risultati_per_canale[canale]["fom"].max(), "o", color=linea.get_color())
    asse_fom.set(xlabel="soglia t [ADC]", ylabel="FOM = S / sqrt(S+B)", xlim=(0, 60)); asse_fom.legend()
    figura_fom.tight_layout(); figura_fom.savefig(cartella_output / "03_fom.png", dpi=130); 


    figura_deriva, asse_deriva = plt.subplots(figsize=(10, 5))    # deriva della linea di base nel run piedistallo
    # Traccia nel tempo la mediana mobile dei conteggi del piedistallo per verificare stabilita' ed eventuali derive
    for canale in CANALI_ADC:
        asse_deriva.plot(dati_piedistallo["time_s"], pd.Series(dati_piedistallo[canale]).rolling(a.finestra, center=True, min_periods=1).median(), label=canale)
    asse_deriva.set(xlabel="tempo [s]", ylabel=f"mediana mobile ADC ({a.finestra} eventi)",
                    title=f"Piedistallo nel tempo: {Path(a.ped).name}"); asse_deriva.legend(ncol=6, fontsize=8)
    figura_deriva.tight_layout(); figura_deriva.savefig(cartella_output / "02_deriva_piedistallo.png", dpi=130); 
    plt.show()
    plt.close(figura_deriva)


if __name__ == "__main__":
    # Definizione degli argomenti da riga di comando con relativi valori predefiniti
    parser = argparse.ArgumentParser(description="Spettro muoni: piedistallo, tagli, sottrazione, matrici")
    parser.add_argument("--muoni", default="muon_ucd.csv", help="CSV run muoni")
    parser.add_argument("--ped", default="piedistalllo.csv", help="CSV run piedistallo")
    parser.add_argument("--out", default="risultati", help="cartella di output")
    parser.add_argument("--k", type=float, default=10, help="taglio a k sigma del piedistallo")
    parser.add_argument("--bin", type=float, default=4, help="larghezza bin degli spettri [ADC]")
    parser.add_argument("--smooth", type=float, default=6, help="sigma del filtro di smoothing [ADC]")
    parser.add_argument("--finestra", type=int, default=51, help="mediana mobile sul piedistallo (eventi); 1 = spenta")
    parser.add_argument("--log", action="store_true", help="scala y logaritmica negli spettri")
    main(parser.parse_args())