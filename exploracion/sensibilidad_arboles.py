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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import caracteristicas, crear_modelo

warnings.filterwarnings("ignore")


def vuelta(i, X, y, n_arboles, semilla, k):
    tr = np.arange(len(y)) != i
    m = crear_modelo("random_forest_bal", n_arboles, semilla)
    if k:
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

    g = pd.read_csv(a.grupos)
    dv = g[g.fuente == "dv"].reset_index(drop=True)
    y = dv.label.values
    todas = [c for c in caracteristicas(g) if not c.startswith("wav_")]
    red = pd.read_csv(a.redundancia)
    reducidas = red[red.conservada].caracteristica.tolist()
    versiones = [("30 características", todas, 0), ("23 no redundantes, k = 3", reducidas, 3)]

    filas = []
    for nombre, feats, k in versiones:
        X = dv[[f + "_med" for f in feats]].values
        for n in a.arboles:
            for s in a.semillas:
                p = Parallel(n_jobs=-1)(delayed(vuelta)(i, X, y, n, s, k) for i in range(len(y)))
                filas.append(dict(version=nombre, arboles=n, semilla=s,
                                  auc=round(roc_auc_score(y, p), 4)))
                print(filas[-1], flush=True)
    res = pd.DataFrame(filas)
    res.to_csv(a.salida, index=False)
    print(res.groupby(["version", "arboles"]).auc.agg(["mean", "std", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
