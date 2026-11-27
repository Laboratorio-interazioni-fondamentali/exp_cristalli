import uproot
import matplotlib.pyplot as plt

R = uproot.open("montecarlo_cristalli.root:T")["R"].array(library="np")
plt.hist(R[R > 0], bins=1000, edgecolor="black")  # R > 0 esclude i cristalli non colpiti
plt.xlabel("Lunghezza percorsa R [m]")
plt.show()