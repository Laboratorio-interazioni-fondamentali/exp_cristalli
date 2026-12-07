import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------------------------------------------------------
# Caricamento dati
# ---------------------------------------------------------------
colonne = [10, 11, 12, 13, 14, 15]
dati = np.loadtxt("analyse/charge_spectra/electron_uc_c1_c5_d_bar_p.csv", delimiter=",", skiprows=1, usecols=colonne)
pedestal = np.loadtxt("analyse/charge_spectra/piedistalllo.csv", delimiter=",", skiprows=1, usecols=colonne)

ped_mean = np.mean(pedestal, axis=0)
ped_median = np.median(pedestal, axis=0)
ped_dvst = np.std(pedestal, axis=0, ddof=1)

print("Piedistallo medio per canale :", np.round(ped_mean, 2))
print("Piedistallo mediano          :", np.round(ped_median, 2))
print("Sigma piedistallo            :", np.round(ped_dvst, 2))

# ---------------------------------------------------------------
# Sottrazione del piedistallo (shift per canale)
# ---------------------------------------------------------------
charge = dati - ped_median         # il piedistallo ora e' centrato su 0
taglio_sigma = 5                    # taglio fisso sopra il rumore
cut = taglio_sigma * ped_dvst       # un valore per canale

# ---------------------------------------------------------------
# Matrice di correlazione (opzionale)
# ---------------------------------------------------------------
ncri = dati.shape[1]
hit = charge > cut
matr = np.zeros((ncri, ncri))
errm = np.zeros((ncri, ncri))
for i in range(ncri):
    quad = np.sum(hit[:, i])
    for j in range(ncri):
        eff = np.sum(hit[:, i] & hit[:, j]) / quad
        matr[i, j] = eff
        errm[i, j] = np.sqrt(eff * (1 - eff) / quad)
print("Matrice efficienze:\n", np.round(matr, 3))
print("Matrice errori:\n", np.round(errm, 3))

# ---------------------------------------------------------------
# Fit del cristallo scelto
# ---------------------------------------------------------------
ch = 2                                   # indice del cristallo (colonna 12)
x_max = 1024 - ped_mean[ch]              # fondo scala ADC dopo lo shift
bins = np.arange(0, x_max, 5.0)          # parte dal taglio, non da -0.5

def gaussian(x, a, mu, sigma):
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

def double_gaussian(x, y0, a1, mu1, sigma1, a2, mu2, sigma2):
    return y0 + gaussian(x, a1, mu1, sigma1) + gaussian(x, a2, mu2, sigma2)

y, bin_edges = np.histogram(charge[:, ch], bins=bins)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_width = bin_edges[1] - bin_edges[0]

# Fitto solo i bin sopra il taglio del piedistallo (cosi' il taglio non biasa il fit)
sel = bin_centers > cut[ch]
x_fit, y_fit = bin_centers[sel], y[sel]
yerr = np.where(y_fit > 0, np.sqrt(y_fit), 1.15)

# p0 -> adatta ai picchi che vedi nell'istogramma
p0 = [0.0, y_fit.max(), 150, 50, y_fit.max() / 10, 250.0, 100]

popt, pcov = curve_fit(double_gaussian, x_fit, y_fit, p0=p0,
                       sigma=yerr, absolute_sigma=True, maxfev=20000)
perr = np.sqrt(np.diag(pcov))
names = ["y0", "A1", "mu1", "sigma1", "A2", "mu2", "sigma2"]
for name, val, e in zip(names, popt, perr):
    print(f"{name}: {val:.4f} ± {e:.4f}")

norm_residuals = (y_fit - double_gaussian(x_fit, *popt)) / yerr
chi2 = np.sum(norm_residuals ** 2)
ndf = len(x_fit) - len(popt)
chi2_red = chi2 / ndf

# ---------------------------------------------------------------
# Grafico
# ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9, 6), sharex=True,
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})

ax1.bar(bin_centers, y, width=bin_width, color='lightgray',
        edgecolor='gray', alpha=0.6, label='Dati (piedistallo sottratto)')
ax1.errorbar(x_fit, y_fit, yerr=yerr, fmt='none', ecolor='black',
             elinewidth=1, capsize=2)
ax1.axvline(cut[ch], color='orange', ls=':', label=f'Taglio {taglio_sigma}$\\sigma_{{ped}}$')

x_smooth = np.linspace(cut[ch], bin_edges[-1], 500)
y0, a1, mu1, sigma1, a2, mu2, sigma2 = popt
ax1.plot(x_smooth, double_gaussian(x_smooth, *popt), 'r-', lw=2,
         label=f'Fit ($\\chi^2$/ndf = {chi2:.1f}/{ndf} = {chi2_red:.2f})')
ax1.plot(x_smooth, y0 + gaussian(x_smooth, a1, mu1, sigma1), 'b--', lw=1.5,
         label=f'Picco 1 ($\\mu_1$ = {mu1:.1f} ± {perr[2]:.1f})')
ax1.plot(x_smooth, y0 + gaussian(x_smooth, a2, mu2, sigma2), 'g--', lw=1.5,
         label=f'Picco 2 ($\\mu_2$ = {mu2:.1f} ± {perr[5]:.1f})')
ax1.set_ylabel('Conteggi / bin')
ax1.legend(loc='upper right', frameon=True)
ax1.grid(True, linestyle=':', alpha=0.5)

ax2.errorbar(x_fit, norm_residuals, yerr=np.ones_like(norm_residuals),
             fmt='o', color='black', markersize=4, elinewidth=1, capsize=2)
ax2.axhline(0, color='red', lw=1)
ax2.axhspan(-1, 1, color='gray', alpha=0.15)
ax2.axhspan(-2, 2, color='gray', alpha=0.08)
ax2.set_ylabel('Residui norm.\n$(y - f)/\\sigma$')
ax2.set_xlabel('Carica [ADC, piedistallo sottratto]')
ax2.set_ylim(-4, 4)
ax2.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()