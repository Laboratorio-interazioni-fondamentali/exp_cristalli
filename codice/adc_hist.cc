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

    string filename = "exampleADC.root";
    string format = "root";

    vector<double> adc[12]; // vettori contenenti i valori ADC grezzi

        // Controllo del formato
    if (format != "txt" && format != "csv" && format != "root") {
        cout << "Formato non riconosciuto!" << endl;
        return;
    }

    cout << "File: " << filename << endl;
    cout << "Formato: " << format << endl;



    // Lettura dei dati dal file

    if (format == "txt" || format == "csv") 
    {
        ifstream file(filename);

        if (!file.is_open()) {
            cout << "Errore: impossibile aprire il file!" << endl;
            return;
        }

        string line;

        while (getline(file, line)) {
            stringstream ss(line);
            double value;
            int channel = 0;

            while (ss >> value && channel < 12) {
                adc[channel].push_back(value);
                channel++;
            }
        }

        file.close();

    } else if (format == "root") 
    {

        TFile *file = TFile::Open(filename.c_str(), "READ"); // apre file in modalità lettura 

        if (!file || file->IsZombie()) { // controlla se il file è stato aperto correttamente
            cout << "Errore nell'apertura del file ROOT!" << endl;
            return;
        }

        TTree *tree = (TTree*)file->Get("adcTree"); // sostituire "NOME_TREE" con il nome effettivo del TTree

        if (!tree) { // controlla se il TTree è stato trovato
            cout << "TTree non trovato!" << endl;
            file->Close();
            return;
        }

        Long64_t nEntries = tree->GetEntries();

        for (int ch = 0; ch < 12; ch++) {

            double value;
            string branchName = "adc" + to_string(ch);

            if (tree->SetBranchAddress(branchName.c_str(), &value) < 0) {
                cout << "Errore nell'associazione del branch "
                    << branchName << endl;
                file->Close();
                return;
            }

            for (Long64_t i = 0; i < nEntries; i++) {
                tree->GetEntry(i);
                adc[ch].push_back(value);
            }

            tree->ResetBranchAddresses();
}
    }



    // Creazione canvas e istogrammi

    TH1D *hist[12];
    TF1 *gauss[12];
    TCanvas *canvas;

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



    // Creazione di un'unica canvas
    canvas = new TCanvas("canvas", "ADC channels", 1200, 800);

    // Suddivisione in 4 colonne e 3 righe
    canvas->Divide(4, 3);

    // Disegno dei 12 istogrammi
    for (int ch = 0; ch < 12; ch++) {

        canvas->cd(ch + 1);

        hist[ch]->Draw();
        gauss[ch]->Draw("SAME");
    }

    // Aggiornamento della canvas
    canvas->Modified();
    canvas->Update();
}

