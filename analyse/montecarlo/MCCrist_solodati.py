import numpy as np
import time

rng = np.random.default_rng(seed=1)

class Detector:
    def __init__(self, xmin, xmax, ymin, ymax, z0, eff=1.):
        self.xmin=xmin
        self.xmax=xmax
        self.ymin=ymin
        self.ymax=ymax
        self.z0=z0
        self.eff=eff

    def hit(self, ray):
        x,y=ray.pos_at_z(self.z0)
        inx=(self.xmin<x) & (x<self.xmax)
        iny=(self.ymin<y) & (y<self.ymax)
        geom_hit=inx & iny
        if self.eff<1:
            return geom_hit &(rng.random(geom_hit.shape)<self.eff)
        return geom_hit

class Cristal:
    def __init__(self, xmin, xmax, ymin, ymax, zup, zdown, eff=1.0):
        self.xmin=xmin
        self.xmax=xmax
        self.ymin=ymin
        self.ymax=ymax
        self.zup=zup
        self.zdown=zdown
        self.eff=eff

    def intersect(self, ray):
        x1=(self.xmin-ray.x0)/ray.tx
        x2=(self.xmax-ray.x0)/ray.tx
        y1=(self.ymin-ray.y0)/ray.ty
        y2=(self.ymax-ray.y0)/ray.ty
        xin=np.maximum(x1, x2)
        xout=np.minimum(x1,x2)
        yin=np.maximum(y1,y2)
        yout=np.minimum(y1, y2)
        z_enter = np.minimum(np.minimum(xin, yin), self.zup)
        z_exit = np.maximum(np.maximum(xout, yout), self.zdown)
        return z_enter, z_exit  

    def hit(self, ray):
        z_enter, z_exit=self.intersect(ray)
        geom_hit=z_enter>z_exit
        if self.eff<1:
            return geom_hit& (rng.random(geom_hit.shape)<self.eff)
        return geom_hit

              
class Ray:

    def __init__(self, x0, y0, costh, phi):
        self.x0=x0
        self.y0=y0
        self.costh=costh
        self.phi=phi
        tanth=np.sqrt(1-self.costh**2)/self.costh
        self.tx=tanth*np.cos(self.phi)
        self.ty=tanth*np.sin(self.phi)

    def pos_at_z(self, z):
        x=self.x0+z*self.tx
        y=self.y0+z*self.ty
        return x,y
    
#sezione geometria detector da modificare a piacimento, caso1: genero da superiore
sizex=0.53
sizey=0.27
detcen=Detector(0, 0.51, -0.09, 0.31, -0.08)
cri1=Cristal(0.09, 0.47, 0.01, 0.115, -0.105, -0.21)
cri2=Cristal(0.09, 0.47, 0.115, 0.22, -0.105, -0.21)
cri3=Cristal(0.09, 0.47, 0.01, 0.115, -0.21, -0.315)
cri4=Cristal(0.09, 0.47, 0.115, 0.22, -0.21, -0.315)
cri5=Cristal(0.09, 0.47, 0.01, 0.115, -0.315, -0.42)
cri6=Cristal(0.09, 0.47, 0.115, 0.22, -0.315, -0.42)
cri=[cri1,cri2,cri3, cri4, cri5, cri6]
detinf=Detector(0, 0.51, -0.09, 0.31, -0.505)

# #sezione geometria detector da modificare a piacimento, caso1: genero da centrale
# sizex=0.51
# sizey=0.40
# detsup=Detector(0, 0.53, 0.09, 0.36, 0.08)
# cri1=Cristal(0.09, 0.47, 0.1, 0.205, -0.025, -0.13)
# cri2=Cristal(0.09, 0.47, 0.205, 0.31, -0.025, -0.13)
# cri3=Cristal(0.09, 0.47, 0.1, 0.205, -0.13, -0.235)
# cri4=Cristal(0.09, 0.47, 0.205, 0.31, -0.13, -0.235)
# cri5=Cristal(0.09, 0.47, 0.1, 0.205, -0.235, -0.34)
# cri6=Cristal(0.09, 0.47, 0.205, 0.31, -0.235, -0.34)
# cri=[cri1,cri2,cri3, cri4, cri5, cri6]
# detinf=Detector(0, 0.51, 0., 0.40, -0.425)

#fisso grandezze significative
t0=time.time()#inizio il conteggio
n=100000000
expo=2.5

#genero casualmente raggi
x0=sizex*rng.random(n)
y0=sizey*rng.random(n)
costh=(rng.random(n))**(1/(1+expo))
phi=2*np.pi*rng.random(n)
raggi=Ray(x0, y0, costh, phi)

#seleziono le hit. i nomi degli array parlano....
hit_inf=detinf.hit(raggi)
hit_cen=detcen.hit(raggi)
hit_cri=np.array([c.hit(raggi) for c in cri])
##calcolo coordinate
p_in = np.full((len(cri), n, 3), np.nan, dtype=np.float64)
p_out = np.full((len(cri), n, 3), np.nan, dtype=np.float64)

for i, c in enumerate(cri):
    z_enter, z_exit=c.intersect(raggi)
    h=hit_cri[i]
    ze=z_enter[h]
    zx=z_exit[h]
    p_in[i, h, 0]=raggi.x0[h]+ raggi.tx[h]*ze
    p_in[i, h, 1]=raggi.y0[h]+ raggi.ty[h]*ze
    p_in[i, h, 2]=ze

    p_out[i, h, 0]=raggi.x0[h]+ raggi.tx[h]*zx
    p_out[i, h, 1]=raggi.y0[h]+ raggi.ty[h]*zx
    p_out[i, h, 2]=zx

#salvo solo eventi con almeno un hit
keep = hit_cen | hit_inf | np.any(hit_cri, axis=0)

np.savez_compressed(
    "analyse/analisi_gn/dati_mc_gen_sopra.npz",
    n_generati=n,
    hit_cen=hit_cen[keep],
    hit_cri=hit_cri[:, keep],
    hit_inf=hit_inf[keep],
    p_in=p_in[:, keep, :],
    p_out=p_out[:, keep, :]
)

print(f"Salvati {np.sum(keep)}/{n} eventi in {time.time() - t0:.2f} s")