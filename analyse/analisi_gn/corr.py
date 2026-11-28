import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

colonne = [10, 11, 12, 13, 14, 15]
dati = np.loadtxt("analyse/charge_spectra/muon_ucd.csv", delimiter=",", skiprows=1, usecols=colonne)
pedestal=np.loadtxt("analyse/charge_spectra/piedistallo_dualtimer.csv", delimiter=",", skiprows=1, usecols=colonne)

ped_mean=np.mean(pedestal[:,], axis=0)
ped_dvst=np.std(pedestal[:,], axis=0, ddof=1)

#test statistici
zpied=(pedestal-ped_mean)/ped_dvst
zmuoni=(dati-ped_mean)/ped_dvst

soglie = [3.0, 5.0, 7.0, 10.0]#quante sigma di distanza

for z in soglie:
    alpha_th = norm.sf(z)  # 1 - Phi(z)
    falsi_emp = np.sum(zpied > z, axis=0)
    frac_sig = np.mean(zmuoni > z, axis=0)
    print(f"per {z} sigma, {alpha_th:<13.2e}, {str(falsi_emp)}, {np.round(frac_sig, 3)}")


# ncri=dati.shape[1] 
# hit=dati>(ped_mean+5*ped_dvst)
# matr=np.zeros((ncri, ncri))
# err=np.zeros((ncri, ncri))

# for i in range(ncri):
#     quad = np.sum(hit[:, i])
#     for j in range(ncri):
#         quint = np.sum(hit[:, i] & hit[:, j])
#         eff = quint / quad
#         matr[i, j] = eff
#         err[i, j] = np.sqrt(eff * (1 - eff) / quad)

# matr_round = np.round(matr, 3)
# err_round = np.round(err, 3)

# print("Matrice efficienze:\n", matr_round)
# print("Matrice errori:\n", err_round)