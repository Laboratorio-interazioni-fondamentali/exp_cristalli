import sys
import numpy as np
import pandas 
import matplotlib.pyplot as plt




def adc_hist():
    filename = "muon_ucd.csv"
    print(f"File: {filename}")

    # 1. Lettura dei dati dal CSV
    try:
        df = pandas.read_csv(filename)
    except OSError:
        print(f"Errore: impossibile aprire il file '{filename}'!")
        return

    # Bin centrati sugli interi 0..1023
    bin_edges = np.arange(-0.5, 1024.5, 1.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    for ch in range(6, 12):
        col_name = f"ch_{ch + 1}"
        data = df[col_name].dropna().to_numpy(dtype=float)

        # 2. Calcolo istogramma
        counts, _ = np.histogram(data, bins=bin_edges)

        print(
            f"Canale {ch} ({col_name})"
            f" - eventi caricati: {len(data)}"
            f" - entries istogramma: {int(counts.sum())}"
        )

        # 7. Grafico su finestra separata per ogni canale
        fig, ax = plt.subplots(figsize=(8, 6), num=f"ADC Channel {ch}")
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

        ax.set_xlim(0, 1024)
        ax.set_title(f"ADC Channel {ch} ({col_name})")
        ax.set_xlabel("ADC counts")
        ax.set_ylabel("Events")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
    
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Uso: python {sys.argv[0]} <nome_file.csv>")
        sys.exit(1)

    adc_hist(sys.argv[1])