#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include "TCanvas.h"
#include "TH1D.h"
#include "TF1.h"
#include "TFile.h"
#include "TTree.h"
#include "TBranch.h"
#include "TString.h"

// MODIFICARE IN BASE AL FILE DA ANALIZZARE:
// - filename: nome o percorso del file
// - format: formato del file ("txt", "csv" oppure "root")
// - Per i file ROOT, sostituire anche "NOME_TREE" con il nome effettivo del TTree.
// - Il nome e la struttura dei branch saranno definiti successivamente,
//   in base a come sono salvati i 12 canali ADC.

void adc_hist() {

    string filename = "pied_1.csv";
    string format = "csv";

    vector<double> adc[12]; // vettori contenenti i valori ADC grezzi

        // Controllo del formato
    if (format != "txt" && format != "csv" && format != "root") {
        cout << "Formato non riconosciuto!" << endl;
        return;
    }

    cout << "File: " << filename << endl;
    cout << "Formato: " << format << endl;



    // Lettura dei dati dal file


    ifstream file(filename);

    if (!file.is_open()) {
        cout << "Errore: impossibile aprire il file!" << endl;
        return;
    }

    string line;
    getline(file, line); // salta la prima riga di intestazione

    while (getline(file, line)) {
        if (line.empty()) continue;

        stringstream ss(line);
        string cell;
        int col = 0;

        while (getline(ss, cell, ',')) {
            // Salta le prime 4 colonne (0..3) e salva ch_1..ch_12 (4..15) in adc[0..11]
            if (col >= 4 && col < 16 && !cell.empty()) {
                adc[col - 4].push_back(stod(cell));
            }
            col++;
        }
    }

    file.close();

    



    // Creazione canvas e istogrammi

    TH1D *hist[12];
    TF1 *gauss[12];


    for (int ch = 0; ch < 12; ch++) {

        // 1. Creazione dell'istogramma
        hist[ch] = new TH1D(
                            Form("hist_ch%d", ch),
                            Form("ADC Channel %d;ADC counts;Events", ch),
                            1024, 0, 1024
                            );

        // 2. Riempimento dell'istogramma
        for (double value : adc[ch]) {
            hist[ch]->Fill(value);
        }

        cout << "Canale " << ch
            << " - eventi caricati: " << adc[ch].size()
            << " - entries istogramma: " << hist[ch]->GetEntries()
            << endl;

        // 3. Calcolo delle statistiche dell'istogramma
        double mean_hist = hist[ch]->GetMean(); // \mu = \frac{1}{N}\sum_{i=1}^{N}x_i
        double sigma_hist = hist[ch]->GetStdDev(); // \sigma = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2}

        // 4. Definizione e applicazione del fit gaussiano
        double xmin = mean_hist - 3 * sigma_hist;
        double xmax = mean_hist + 3 * sigma_hist;

        gauss[ch] = new TF1(
                            Form("gauss_ch%d", ch),
                            "gaus",
                            xmin,
                            xmax
                            );

        hist[ch]->Fit(gauss[ch], "RQ0");

        // 6. Recupero dei parametri del fit
        double mean_gauss = gauss[ch]->GetParameter(1);
        double sigma_gauss = gauss[ch]->GetParameter(2);

        // 7. Conversione in pC
        double mean_pC = mean_hist * 0.25;
        double sigma_pC = sigma_hist * 0.25;

        double mean_gauss_pC = mean_gauss * 0.25;
        double sigma_gauss_pC = sigma_gauss * 0.25;

        // 8. Stampa dei risultati
        cout << "\nCanale " << ch << endl;

        cout << "Statistiche istogramma:"
            << "\nMedia = " << mean_hist << " ADC"
            << "\nSigma = " << sigma_hist << " ADC"
            << "\nMedia = " << mean_pC << " pC"
            << "\nSigma = " << sigma_pC << " pC" << endl;

        cout << "Fit gaussiano:"
            << "\nMedia = " << mean_gauss << " ADC"
            << "\nSigma = " << sigma_gauss << " ADC"
            << "\nMedia = " << mean_gauss_pC << " pC"
            << "\nSigma = " << sigma_gauss_pC << " pC" << endl;
    }




    TCanvas *canvas[12];

    for (int ch = 0; ch < 12; ch++) {
            canvas[ch] = new TCanvas(
                Form("canvas_ch%d", ch),
                Form("ADC Channel %d", ch),
                800, 600
            );

            canvas[ch]->cd();
            hist[ch]->Draw();
            gauss[ch]->Draw("SAME");

            canvas[ch]->Modified();
            canvas[ch]->Update();
        }
}

