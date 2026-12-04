import numpy as np
import matplotlib.pyplot as plt

#sezione da tenere sempre attiva
colonne = [10, 11, 12, 13, 14, 15]
dati = np.loadtxt("analyse/charge_spectra/electron_uc_c1_c5_d_bar_p.csv", delimiter=",", skiprows=1, usecols=colonne)
pedestal=np.loadtxt("analyse/charge_spectra/muon_ucd.csv", delimiter=",", skiprows=1, usecols=colonne)
ped_mean=np.mean(pedestal[:,], axis=0)
ped_median=np.median(pedestal[:,], axis=0)
ped_dvst=np.std(pedestal[:,], axis=0, ddof=1)
ndati=len(dati[:, 0])
nped=len(pedestal[:, 0])
norm=ndati/nped

#attiva questa sezione per matrice di correlazione dei conteggi
ncri=dati.shape[1] 
hit=dati>(ped_mean+5*ped_dvst)
matr=np.zeros((ncri, ncri))
err=np.zeros((ncri, ncri))

for i in range(ncri):
    quad = np.sum(hit[:, i])
    for j in range(ncri):
        quint = np.sum(hit[:, i] & hit[:, j])
        eff = quint / quad
        matr[i, j] = eff
        err[i, j] = np.sqrt(eff * (1 - eff) / quad)

matr_round = np.round(matr, 3)
err_round = np.round(err, 3)

print("Matrice efficienze:\n", matr_round)
print("Matrice errori:\n", err_round)

# #test statistici
# zpied=(pedestal-ped_mean)/ped_dvst
# zmuoni=(dati-ped_mean)/ped_dvst
# soglie =np.linspace(0, 10, 200)#quante sigma di distanza
# signific=np.zeros((len(soglie), dati.shape[1]))
# for i, z in enumerate(soglie):
#     Sig_i=np.sum(zmuoni>z, axis=0)
#     Back_i=np.sum(zpied>z, axis=0)
#     Backg=Back_i*norm
#     Sig=Sig_i-Backg
#     signific[i]=Sig/np.sqrt(Sig+Backg)

# ind_max=np.argmax(signific, axis=0)
# z_best=soglie[ind_max]
# maxsig=signific[ind_max, np.arange(dati.shape[1])]

# # for col, z_opt, s_val in zip(colonne, z_best, maxsig):
# #     print(f"Canale {col}: soglia ottimale = {z_opt:.2f} sigma (S/sqrt(S+B) = {s_val:.2f})")

# mask=zmuoni>z_best
# charge=dati-ped_mean
# taglio=np.where(mask, charge, np.nan)
# ##vedere i dati in istogramma
# bins = np.arange(-0.5, 1024.5, 1.0)
for i in range(6):
    fig, (ax1, ax2)=plt.subplots(2,1, sharex=True)
    ax1.hist(dati[:,i], bins=40, edgecolor="black")
    ax2.hist(pedestal[:,i], bins=40, edgecolor="black")
    ax1.set_yscale('log')
    # plt.ylim(0, 250)
    # plt.xlim(0, 1024)
    plt.show()
