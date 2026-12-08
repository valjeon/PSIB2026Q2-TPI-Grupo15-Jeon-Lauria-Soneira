"""Sensibilidad del MLP a la cantidad de neuronas de la capa oculta y a la semilla.

Repite la validación interna (una ecografía afuera por vez; por defecto las 44 de Dataverse que quedan al reservar
6 de prueba, como seleccion_k.py; con --sin-prueba, las 50) del MLP con
distintos tamaños de capa oculta y varias semillas, y reporta el AUC. Dos versiones: con las
30 características y con la reducida (23 no redundantes, k = 3 elegidas dentro de cada vuelta).
Sirve para ver si 16 neuronas es un valor razonable o si una red más chica rinde igual.

Uso, desde la raíz del repo:
  python exploracion/sensibilidad_neuronas.py
Salida: reports/sensibilidad_neuronas.csv (con --sin-prueba, usar --salida para no pisarlo)
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# clasificar.py está en esta misma carpeta (exploracion/); de ahí se toma la lista de características.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import caracteristicas

warnings.filterwarnings("ignore")


def vuelta(i, X, y, neuronas, semilla, k):
    tr = np.arange(len(y)) != i
    # todas las ecografías menos la i (hay una fila por ecografía)
    # Mismo MLP que en la clasificación del informe: relleno de faltantes con la mediana, escalado
    # y una sola capa oculta; alpha = 1e-2 es la regularización L2. Lo único que cambia entre
    # corridas es el tamaño de la capa oculta (neuronas) y la semilla de la inicialización.
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      MLPClassifier(hidden_layer_sizes=(neuronas,), alpha=1e-2,
                                    max_iter=3000, random_state=semilla))
    if k:
        # versión reducida: el selector (puntaje F) va dentro del pipeline, así se rehace en cada
        # vuelta con los datos de entrenamiento y no hay fuga por la selección. k = 0 no selecciona.
        m.steps.insert(1, ("selector", SelectKBest(f_classif, k=k)))
    return m.fit(X[tr], y[tr]).predict_proba(X[i:i + 1])[0, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="reports/caracteristicas_grupos.csv")
    ap.add_argument("--redundancia", default="reports/redundancia_grupos.csv")
    ap.add_argument("--salida", default="reports/sensibilidad_neuronas.csv")
    ap.add_argument("--neuronas", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--sin-prueba", action="store_true",
                    help="usa las 50 ecografías en vez de las 44 que quedan al reservar 6 de prueba")
    ap.add_argument("--semilla-prueba", type=int, default=0,
                    help="semilla con que seleccion_k.py reserva las 6 ecografías de prueba")
    a = ap.parse_args()
    # una fila por ecografía de Dataverse (mediana de las características de sus imágenes)
    g = pd.read_csv(a.grupos)
    dv = g[g.fuente == "dv"].reset_index(drop=True)
    if not a.sin_prueba:   # mismas 6 de prueba que seleccion_k.py (3 SOP + 3 sanas), fuera de todo
        r = np.random.default_rng(a.semilla_prueba)
        prueba = np.r_[r.choice(np.where(dv.label == 1)[0], 3, replace=False),
                       r.choice(np.where(dv.label == 0)[0], 3, replace=False)]
        dv = dv.drop(index=prueba).reset_index(drop=True)
    y = dv.label.values
    print(f"{len(y)} ecografías ({y.sum()} SOP)")
    # las 30 características del clasificador (sin las wavelet, que son aparte)
    todas = [c for c in caracteristicas(g) if not c.startswith("wav_")]
     # las 23 que quedan tras agrupar las de correlación de Spearman >= 0,9 y conservar una por grupo
    red = pd.read_csv(a.redundancia)
    reducidas = red[red.conservada].caracteristica.tolist()
     # (nombre, características, k): k = 0 usa todas las de la lista; k = 3 se queda con las 3 de mayor F
    versiones = [("30 características", todas, 0), ("23 no redundantes, k = 3", reducidas, 3)]

    filas = []
    for nombre, feats, k in versiones:
        X = dv[[f + "_med" for f in feats]].values
        for n in a.neuronas:
            for s in a.semillas:
                # las vueltas son independientes, así que se reparten entre los núcleos disponibles;
                # p queda con la probabilidad de cada ecografía cuando se la deja afuera
                p = Parallel(n_jobs=-1)(delayed(vuelta)(i, X, y, n, s, k) for i in range(len(y)))
                  # un AUC por ecografía (no por imagen) para cada combinación de neuronas y semilla
                filas.append(dict(version=nombre, neuronas=n, semilla=s,
                                  auc=round(roc_auc_score(y, p), 4)))
                print(filas[-1], flush=True)
    res = pd.DataFrame(filas)
    res.to_csv(a.salida, index=False)
    # resumen: si la media casi no cambia entre tamaños (misma versión), el número de neuronas no
    # condiciona el resultado; el desvío entre semillas muestra cuánto depende de la inicialización
    print(res.groupby(["version", "neuronas"]).auc.agg(["mean", "std", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
