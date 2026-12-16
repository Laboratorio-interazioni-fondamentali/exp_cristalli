import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=1)
#estrai dati mc
mc=np.load("analyse/analisi_gn/dati_mc_gen_sopra.npz")
hit_inf=mc["hit_inf"]
hit_cen=mc["hit_cen"]#"hit_sup"
hit_cri=mc["hit_cri"]  # indici 0..5 per cri1..cri6
p_in=mc["p_in"]        # shape: (6, n_cen, 3) -> [cristallo, evento, (x,y,z)]
p_out=mc["p_out"]      # shape: (6, n_cen, 3)

# Definisci la coincidenza (tutti gli eventi nel file hanno già colpito detsup!)
# ~ importante per negare array
concid = (hit_inf) &hit_cen
doppie = np.sum(concid)

# 1. Accettanze e lunghezze, generazioni di fotoni
Y=40000 #fotoni al metro per frank tamm
lambda_att=0.5 #da definire tramite fit o considerazioni 
eps_geo=0.5
QE=0.2
for idx in range(6):
    hit_tripla = concid & hit_cri[idx]
    triple = np.sum(hit_tripla)
    
    eff = triple / doppie
    err = np.sqrt(eff * (1 - eff) / doppie)
    print(f"Accettanza cristallo {idx+1}: {eff:.4f} ± {err:.4f}")
    p_in_triple=p_in[idx, hit_tripla]
    p_out_triple=p_out[idx, hit_tripla]
    # Lunghezza calcolata direttamente dalle coordinate (x,y,z) salvate
    lunghezze = np.linalg.norm(p_in_triple - p_out_triple, axis=1)
    p_mid=0.5*(p_in_triple+p_out_triple)
    x_mid=p_mid[:,0]
    d = np.abs(x_mid - 0.47)
    Y_surv = Y*lunghezze*np.exp(-d / lambda_att) * eps_geo * QE
    Y_pois= rng.poisson(Y_surv)
    plt.hist(Y_pois, bins="auto", edgecolor="black")
    plt.title(f"Lunghezza in Cristallo {idx+1}")
    plt.show()

# 2. Matrice di correlazione
hit4 = hit_cri[:, concid]
ncri = len(hit_cri)
matr = np.zeros((ncri, ncri))
err = np.zeros((ncri, ncri))

for i in range(ncri):
    quad = np.sum(hit4[i])
    for j in range(ncri):
        quint = np.sum(hit4[i] & hit4[j])
        e = quint / quad
        matr[i, j] = e
        err[i, j] = np.sqrt(e * (1 - e) / quad)

print("Matrice di prob condizionata:")
print(np.round(matr, 4))
print(np.round(err, 4))