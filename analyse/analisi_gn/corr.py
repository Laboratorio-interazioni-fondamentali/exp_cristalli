import numpy as np
import matplotlib.pyplot as plt

colonne = [0, 1, 10, 11, 12, 13, 14, 15]
dati = np.loadtxt("analyse/charge_spectra/muon_ucd.csv", delimiter=",", skiprows=1, usecols=colonne)
pedestal=np.loadtxt("analyse/charge_spectra/piedistallo_dualtimer.csv", delimiter=",", skiprows=1, usecols=colonne)

ped_mean=np.mean(pedestal[:, 2:8], axis=0)
ped_dvst=np.std(pedestal[:, 2:8], axis=0, ddof=1)
for i in range(6):
    plt.hist(pedestal[:,i], bins=1024, edgecolor="black")
    plt.ylim(0, 250)
    plt.xlim(0, 1024)
    plt.show()
