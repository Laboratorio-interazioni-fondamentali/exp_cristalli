import numpy as np
import pandas 
import matplotlib.pyplot as plt




def adc_hist():
    filename = "piedistallo_dualtimer.csv"
    print(f"File: {filename}")

    # 1. Lettura dei dati dal CSV
    try:
        df = pandas.read_csv(filename)
    except OSError:
        print("Errore: impossibile aprire il file!")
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

        # 3. Statistiche campionarie
        mean_hist = np.mean(data)
        sigma_hist = np.std(data, ddof=1)

        pedestal = np.median(data) # mediana meno sensibile a valore anomali (robusta)
        sigma_pedestal = np.std(data, ddof=1)

        print(f"Pedestal = {pedestal:.2f} ADC")
        print(f"Pedestal uncertainty = {sigma_pedestal:.2f} ADC")

        # 5. Conversione in pC (0.25 pC/ADC count)
        mean_pC = mean_hist * 0.25
        sigma_pC = sigma_hist * 0.25

        # 6. Stampa dei risultati
        print(f"\nCanale {ch}")
        print(
            "Statistiche istogramma:"
            f"\nMedia = {mean_hist:.4f} ADC"
            f"\nSigma = {sigma_hist:.4f} ADC"
            f"\nMedia = {mean_pC:.4f} pC"
            f"\nSigma = {sigma_pC:.4f} pC"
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

        ax.set_xlim(max(0, mean_hist - 15), min(1024, mean_hist + 15))
        ax.set_title(f"ADC Channel {ch} ({col_name})")
        ax.set_xlabel("ADC counts")
        ax.set_ylabel("Events")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
    
    plt.show()


if __name__ == "__main__":
    adc_hist()