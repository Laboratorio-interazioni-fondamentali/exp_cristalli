import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

#sezione da tenere sempre attiva
colonne = [10, 11, 12, 13, 14, 15]
dati = np.loadtxt("analyse/charge_spectra/electron_uc_c1_c5_d_bar_p.csv", delimiter=",", skiprows=1, usecols=colonne)
pedestal=np.loadtxt("analyse/charge_spectra/piedistallo_dualtimer.csv", delimiter=",", skiprows=1, usecols=colonne)
ped_mean=np.mean(pedestal[:,], axis=0)
ped_median=np.median(pedestal[:,], axis=0)
ped_dvst=np.std(pedestal[:,], axis=0, ddof=1)
ndati=len(dati[:, 0])
nped=len(pedestal[:, 0])
norm=ndati/nped

print(f"La media dei piedistalli ")

#attiva questa sezione per matrice di correlazione dei conteggi
ncri=dati.shape[1] 
hit=dati>(ped_mean+3*ped_dvst)
charge=np.where(hit, dati-ped_median, np.nan)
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

print("Matrice P(i|j):\n", matr_round)
print("Matrice errori:\n", err_round)
'''probabilmente inutile: non devo riconoscere un vero è proprio fondo su tutti i dati... devo solo scartare un piedistallo'''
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
#     valid = (Sig_i > 0) & (Sig > 0)
#     signific[i] = np.where(valid, Sig / np.sqrt(np.where(valid, Sig_i, 1.0)), 0.0)

# ind_max=np.argmax(signific, axis=0)
# z_best=soglie[ind_max]
# maxsig=signific[ind_max, np.arange(dati.shape[1])]
# print(z_best)
# # for col, z_opt, s_val in zip(colonne, z_best, maxsig):
# #     print(f"Canale {col}: soglia ottimale = {z_opt:.2f} sigma (S/sqrt(S+B) = {s_val:.2f})")

# mask=zmuoni>z_best
# charge=dati-ped_mean
# taglio=np.where(mask, charge, np.nan)
##vedere i dati in istogramma
bins = np.arange(-0.5, 1024.5, 5.0)
# for i in range(5):
#     fig, (ax1, ax2)=plt.subplots(2,1, sharex=True)
#     ax1.hist(charge[:,i], bins=bins, edgecolor="black")
#     ax2.hist(pedestal[:,i], bins="auto", edgecolor="black")
#     plt.ylim(0, 250)
#     plt.xlim(0, 1024)
#     plt.show()


##fit con doppia gaussiana del segnale del cristallo 3
# Definizione del modello (somma di due gaussiane + baseline)
from scipy.stats import exponnorm, crystalball, skewnorm
def expmodgauss(x, y0, A, mu, sigma, K):
    return y0 + A * exponnorm.pdf(x, K, loc=mu, scale=sigma) / exponnorm.pdf(mu, K, loc=mu, scale=sigma)
def gaussian(x, a, mu, sigma):
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))



p0 = [0.0, 1e3, 150, 50, 30]

y,bin_edges=np.histogram(charge[:,2], bins=bins)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_width=bin_edges[1]-bin_edges[0]
yerr=np.where(y>0, np.sqrt(y), 1.15)
# Esecuzione del fit (x_data e y_data sono gli array dei dati)
popt, pcov = curve_fit(expmodgauss, bin_centers, y,sigma=yerr, p0=p0, absolute_sigma=True)

# Estrazione parametri ottimizzati e relative incertezze (1 sigma)
perr = np.sqrt(np.diag(pcov))
names = ["y0", "A1", "mu1", "sigma1", "A2", "mu2", "sigma2"]

for name, val, err in zip(names, popt, perr):
    print(f"{name}: {val:.4f} ± {err:.4f}")

y_model = expmodgauss(bin_centers, *popt)
norm_residuals = (y - y_model) / yerr

chi2 = np.sum(norm_residuals ** 2)
ndf = len(bin_centers) - len(popt)  # Gradi di libertà = N_bin_validi - N_parametri
chi2_red = chi2 / ndf

# 5. Creazione della figura con 2 subplots (rapporto altezze 3:1)
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9, 6), sharex=True,
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08}
)

# --- Pannello superiore: Istogramma e curve ---
ax1.bar(
    bin_centers,y, width=bin_width,
    color='lightgray', edgecolor='gray', alpha=0.6, label='Dati (istogramma)'
)
ax1.errorbar(
    bin_centers, y, yerr=yerr,
    fmt='none', ecolor='black', elinewidth=1, capsize=2
)

# Griglia fine per disegnare curve lisce
x_smooth = np.linspace(bin_edges[0], bin_edges[-1], 500)
y0, a1, mu1, sigma1, a2= popt

ax1.plot(x_smooth, expmodgauss(x_smooth, *popt), 'r-', lw=2,
         label=f'Fit totale ($\\chi^2$/ndf = {chi2:.1f}/{ndf} = {chi2_red:.2f})')

ax1.set_ylabel('Conteggi / bin')
ax1.legend(loc='upper right', frameon=True)
ax1.grid(True, linestyle=':', alpha=0.5)

# --- Pannello inferiore: Residui normalizzati ---
# Essendo già divisi per y_err, la barra d'errore di ciascun punto vale 1
ax2.errorbar(
    bin_centers, norm_residuals, yerr=np.ones_like(norm_residuals),
    fmt='o', color='black', markersize=4, elinewidth=1, capsize=2
)
ax2.axhline(0, color='red', linestyle='-', lw=1)
ax2.axhspan(-1, 1, color='gray', alpha=0.15)  # Banda ±1 sigma
ax2.axhspan(-2, 2, color='gray', alpha=0.08)  # Banda ±2 sigma

ax2.set_ylabel('Residui norm.\n$(y - f)/\\sigma$')
ax2.set_xlabel('Tempo [ns]')
ax2.set_ylim(-4, 4)
ax2.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()