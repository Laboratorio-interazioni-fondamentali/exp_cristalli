import uproot
import numpy as np
import matplotlib.pyplot as plt

R = uproot.open("montecarlo_cristalli.root:T")["R"].array(library="np")

hit = (R > 0).astype(float) # 0 o 1, shape = ( N eventi, 6) righe eventi, colonne i 6 cristalli
coinc = hit.T @ hit # prodotto matriciale # prodotto matriciale tra hit trasposta e hit. esce matrice di shape (6, 6) 
# coinc è matrice che contiene 11 numero eventi visti da 1, 12 numero eventi visti da 1 e da 2 assieme ...


P = coinc / np.diag(coinc)[:, None]  # P[i, j] = P(j colpisce | i colpisce) divido ogni riga i per numero eventi del cristallo i


# Correlazione delle distanze percorse
n = R.shape[1]
corr = np.zeros((n, n))

corr = np.corrcoef(R, rowvar=False)

print("Matrice di correlazione:")
print(np.round(corr, 3))


print(np.round(P, 3))
plt.imshow(P, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="P(j | i)")
plt.xlabel("Cristallo j")
plt.ylabel("Cristallo i (dato)")

plt.figure()
plt.hist(R[R > 0], bins=100, edgecolor="black")
plt.xlabel("Lunghezza percorsa R [m]")

plt.figure()
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlazione Pearson")
plt.xlabel("Cristallo j")
plt.ylabel("Cristallo i")
plt.title("Correlazione delle lunghezze percorse")
plt.show()
