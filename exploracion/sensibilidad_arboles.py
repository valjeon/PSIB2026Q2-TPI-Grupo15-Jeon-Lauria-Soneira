"""Sensibilidad del random forest a la cantidad de árboles y a la semilla.

Repite la validación interna (una ecografía afuera por vez, 50 de Dataverse) del random
forest balanceado con distintas cantidades de árboles y varias semillas, y reporta el AUC.
Dos versiones: con las 30 características y con la reducida (23 no redundantes, k = 3 elegidas
dentro de cada vuelta). Sirve para justificar que 300 árboles es un valor suficientemente
grande y que el resultado no depende de la semilla.

Uso, desde la raíz del repo:
  python exploracion/sensibilidad_arboles.py
Salida: reports/sensibilidad_arboles.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score

# clasificar.py está en esta misma carpeta (exploracion/); de ahí se toma la lista de
# características y la función que arma el modelo, para usar exactamente el mismo random forest
# que en la clasificación del informe.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import caracteristicas, crear_modelo

warnings.filterwarnings("ignore")


def vuelta(i, X, y, n_arboles, semilla, k):
    tr = np.arange(len(y)) != i  # todas las ecografías menos la i (hay una fila por ecografía)
    m = crear_modelo("random_forest_bal", n_arboles, semilla)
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
    ap.add_argument("--salida", default="reports/sensibilidad_arboles.csv")
    ap.add_argument("--arboles", type=int, nargs="+", default=[100, 300, 500, 1000])
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()

    g = pd.read_csv(a.grupos)  # una fila por ecografía de Dataverse (mediana de las características de sus imágenes)
    dv = g[g.fuente == "dv"].reset_index(drop=True)
    y = dv.label.values  # las 30 características del clasificador (sin las wavelet, que son aparte)
    todas = [c for c in caracteristicas(g) if not c.startswith("wav_")]  # las 23 que quedan tras agrupar las de correlación de Spearman >= 0,9 y conservar una por grupo
    red = pd.read_csv(a.redundancia)
    reducidas = red[red.conservada].caracteristica.tolist()   # (nombre, características, k): k = 0 usa todas las de la lista; k = 3 se queda con las 3 de mayor F
    versiones = [("30 características", todas, 0), ("23 no redundantes, k = 3", reducidas, 3)]

    filas = []
    for nombre, feats, k in versiones:
        X = dv[[f + "_med" for f in feats]].values
        for n in a.arboles:
            for s in a.semillas:
                # las vueltas son independientes, así que se reparten entre los núcleos disponibles;
                # p queda con la probabilidad de cada ecografía cuando se la deja afuera
                p = Parallel(n_jobs=-1)(delayed(vuelta)(i, X, y, n, s, k) for i in range(len(y)))
                 # un AUC por ecografía (no por imagen) para cada combinación de árboles y semilla
                filas.append(dict(version=nombre, arboles=n, semilla=s,
                                  auc=round(roc_auc_score(y, p), 4)))
                print(filas[-1], flush=True)
    res = pd.DataFrame(filas)
    res.to_csv(a.salida, index=False)
    # resumen: si la media casi no cambia entre cantidades de árboles (misma versión) y el desvío
    # entre semillas es chico, 300 árboles es suficiente y el resultado no depende de la semilla
    print(res.groupby(["version", "arboles"]).auc.agg(["mean", "std", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
