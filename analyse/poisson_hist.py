import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
from scipy.optimize import curve_fit
from scipy.stats import chi2

# data load

x = np.array([
    83, 77, 82, 80, 78, 80, 69, 79, 72, 99, 82, 92, 79, 64, 67, 87,
    102, 80, 87, 73, 89, 86, 76, 62, 98, 68, 89, 98, 76, 74, 88, 81,
    64, 77, 86, 87, 84, 78, 93, 74, 74, 71, 79, 68, 76, 88, 75, 84,
    62, 88, 88, 85, 79, 101, 78, 73, 89, 79, 89, 79, 92, 83, 86, 90,
    100, 76, 69, 72, 70, 87, 75, 92, 74, 71, 64, 80, 70, 87
])

# media dati:
media = np.mean(x)
sigma_media = np.sqrt(media/len(x))

#bin width
bin_width = 2

# Estremi dei dati
n_min = int(np.min(x))
n_max = int(np.max(x))

# Istogramma: bin centrati sui numeri interi
bins = np.arange(n_min - 0.5, n_max + bin_width + 0.5, bin_width)

######################## plot istogramma e poissoniana sopra con mu = media : ###############

# istogramma 1
plt.hist(x , bins=bins, density = True, alpha=1,
         label="Dati sperimentali")

# Poissoniana con media uguale alla media dei dati
n = np.arange(n_min, n_max + 1)

# Poissoniana con media uguale alla media dei dati
n = np.arange(n_min, n_max + 1)


plt.plot(n, poisson.pmf(n, mu=media), "-", color = 'red', label=f"Poisson (media = {media:.2f})")
plt.xlabel("Numero di eventi")
plt.ylabel("Occorrenze")
plt.title("Istogramma e distribuzione di Poisson")
plt.legend()
plt.show()

######################## fit  con poissoniana : ###############

# Calcolo istogramma e centri dei bin
counts, bin_edges = np.histogram(x, bins=bins)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# 1. Funzione per il fit scalata con bin_width
def poisson_func(k, mu, norm):
    return bin_width * norm * poisson.pmf(np.round(k), mu)

# 2. Fit dei dati
errors = np.sqrt(np.maximum(counts, 1))
p0 = [np.mean(x), len(x)]
popt, pcov = curve_fit( poisson_func, bin_centers, counts, p0 = p0, sigma = errors, absolute_sigma=True)

# parametri
mu_fit, norm_fit = popt
mu_err = np.sqrt(pcov[0, 0])




#caloclo chi quadro
counts_expected = poisson_func(bin_centers, mu_fit, norm_fit)

residuals = (counts - counts_expected) / errors
chi2_stat = np.sum(residuals ** 2)

# gradi libertà
n_params = 2
ndof = len(counts) - n_params
#p_value
p_value = chi2.sf(chi2_stat, ndof)

# 3. Grafico
plt.figure(figsize=(9, 6))

plt.hist(x, bins = bins, color = 'skyblue', edgecolor = 'black', alpha = 0.7, 
         label = f"Dati (bin = {bin_width})")

plt.errorbar(bin_centers, counts, yerr = np.sqrt(counts), fmt='o', color='black', # errore poissoniano sui bin 
             capsize=3)

x_fine = np.linspace(n_min, n_max, 200)

label_fit = (
    rf"Fit Poisson: $\mu_f = {mu_fit:.2f} \pm {mu_err:.2f}$" "\n"
    rf"Media camp.: $\mu_c = {media :.2f} \pm {sigma_media:.2f}$" "\n"
    rf"$\chi^2/\mathrm{{ndof}} = {chi2_stat:.1f}/{ndof}$ " "\n"
    rf"$p\mathrm{{-value}} = {p_value*100:.1f}\%$" 
)

plt.plot(x_fine, poisson_func(x_fine, mu_fit, norm_fit), color='red', linewidth=2, 
         label = label_fit)

plt.xlabel("Numero di eventi", fontsize = 45)
plt.ylabel("Occorrenze per bin", fontsize = 45)
plt.title(f"Istogramma (bin width = {bin_width}) e fit di Poisson", fontsize = 42)
plt.grid(True, linestyle='--', alpha = 0.4)
plt.tick_params( axis = 'both', labelsize = 35)

plt.legend(fontsize=28, framealpha=0.3) # loc='upper right'


print(f"Risultato del fit (bin_width = {bin_width}):")
print(f"Mu_media =              {media:.3f} +/- {sigma_media}")
print(f"Mu_fit=                 {mu_fit:.3f} +/- {mu_err:.3f}")
print(f"Eventi reali nel file:  {len(x)}")
print(f"Eventi stimati dal fit: {norm_fit:.1f}")


print(f"Chi2 (chi2_stat):        {chi2_stat:.2f}")
print(f"Gradi di liberta (ndof): {ndof}")

print(f"p-value:                 {p_value:.4f} ({p_value * 100:.2f}%)")

plt.tight_layout()
plt.show()

