"""Características clínicas fijadas a priori (conteo de folículos y derivadas) vs. las 55 completas.

Subconjunto elegido por criterio clínico (criterios de Rotterdam: más folículos antrales en el ovario),
SIN buscar entre las 55: n_foliculos solo, y clinicas5 = n_foliculos, densidad, fracción de área
folicular, dominancia del folículo mayor y diámetro medio relativo. Mismos modelos (random forest,
MLP) más regresión logística, validación leave-one-ecografía-out, IC95% por bootstrap de ecografías.
Salida: exploracion/reports/clinicas_a_priori.csv

Uso (desde la raíz del repo)
    python exploracion/anexo/clinicas_a_priori.py
"""
from pathlib import Path
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from clasificacion_base import loeo, modelos, SALIDA
from ablacion_wavelet import metrica, remuestreos, ic
df=pd.read_csv(SALIDA/'caracteristicas_finales.csv'); df['y']=(df.clase=='sop').astype(int)
clin=['n_foliculos','densidad_x1e4px','frac_area_foliculos','dominancia_max','diam_eq_rel_medio']
mods=dict(modelos()); mods['logistica']=lambda: make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
rows=[]
for exp,sub in (('B_solo_DV',df[df.fuente=='dv']),('A_todas',df)):
    for fs,cols in (('n_foliculos',['n_foliculos']),('clinicas5',clin)):
        for mn,h in mods.items():
            t=loeo(sub,cols,h,40).sort_index(); y=t.y.values; p=t.p.values
            M=[metrica(y[i],p[i]) for i in remuestreos(y,np.random.default_rng(0))]
            pt=metrica(y,p); r=dict(exp=exp,feat=fs,modelo=mn,**{k:round(pt[k],3) for k in('acc','auc','sens','espec')})
            for m in('acc','auc'):
                _,lo,hi=ic([x[m] for x in M]); r[m+'_ic']=f"[{lo:.2f},{hi:.2f}]"
            rows.append(r)
pd.set_option('display.width',200); out=pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(SALIDA/'clinicas_a_priori.csv',index=False)
