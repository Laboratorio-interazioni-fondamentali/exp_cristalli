
import sys
import numpy as np
import pandas
import matplotlib.pyplot as plt


def adc_hist(filename):

    print(f"File: {filename}")

    # 1. Lettura dei dati dal CSV
    try:
        df = pandas.read_csv(filename)

    except OSError:
        print(f"Errore: impossibile aprire il file '{filename}'!")
        return

    # 2. Controllo che le colonne dei sei cristalli esistano
    channels = [f"ch_{i}" for i in range(7, 13)]

    for col in channels:
        if col not in df.columns:
            print(f"Errore: colonna '{col}' non trovata nel CSV!")
            print("Colonne disponibili:", list(df.columns))
            return

    # 3. Bin centrati sugli interi 0..1023
    bin_edges = np.arange(-0.5, 1024.5, 1.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # 4. Ciclo sui sei canali
    for ch in range(6, 12):

        col_name = f"ch_{ch + 1}"

        data = df[col_name].dropna().to_numpy(dtype=float)

        # Calcolo istogramma
        counts, _ = np.histogram(data, bins=bin_edges)

        print(
            f"Canale {ch + 1} ({col_name})"
            f" - eventi caricati: {len(data)}"
            f" - entries istogramma: {int(counts.sum())}"
        )

        # 5. Creazione grafico
        fig, ax = plt.subplots(
            figsize=(8, 6),
            num=f"ADC Channel {ch + 1}"
        )

        # Permette di chiudere la finestra premendo q
        def on_key(event):
            if event.key == "q":
                plt.close(event.canvas.figure)

        fig.canvas.mpl_connect("key_press_event", on_key)

        ax.bar(
            bin_centers,
            counts,
            width=1.0,
            color="steelblue",
            edgecolor="black",
            alpha=0.75,
            label="Dati ADC",
        )

        # Scala semilog sull'asse Y (utile per vedere eventuali code)
        ax.set_yscale("log")
        ax.set_ylim(0.5, counts.max() * 2)  # evita il problema di log(0)

        # Zoom automatico attorno al picco (es. +/- 40 canali)
        peak_bin = bin_centers[np.argmax(counts)]
        ax.set_xlim(max(0, peak_bin - 40), min(1024, peak_bin + 40))
        ax.set_title(f"Piedistallo Canale {ch + 1} (Cristallo {ch - 5})")
        ax.set_xlabel("ADC counts")
        ax.set_ylabel("Events")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

        fig.tight_layout()

    # 6. Mostra tutti i grafici
    plt.show()


# 7. Esecuzione del programma
if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(f"Uso: python {sys.argv[0]} <nome_file.csv>")
        sys.exit(1)

    adc_hist(sys.argv[1])
