"""Búsqueda de hiperparámetros (grid search) ANIDADA con validación por ecografía.

Para cada ecografía de prueba (loop externo, leave-one-ecografía-out) se elige la mejor
combinación de hiperparámetros SOLO con las ecografías de entrenamiento, mediante un
StratifiedGroupKFold(3) interno (los grupos son ecografías, por eso no hay fuga de variantes de
una misma ecografía entre los folds internos). Después se reajusta con esa combinación y se
predice la ecografía de prueba, que nunca intervino en la elección. Es lo único que permite
reportar el rendimiento de un modelo "tuneado" sin optimismo.

Experimento: solo Dataverse (50 pacientes, 13 SOP), con las 55 características completas y con las
5 clínicas a priori. Se compara contra los mismos modelos con hiperparámetros fijos (los de
clasificacion_base.py) usando el mismo remuestreo bootstrap por ecografía.

Grillas
  random forest : max_depth {3, 6, None} x min_samples_leaf {2, 5}
  MLP           : hidden_layer_sizes {(16,), (32, 16)} x alpha {1e-3, 1e-1, 1.0}
  puntaje interno: AUC por imagen

Uso (desde la raíz del repo)
    python exploracion/anexo/gridsearch_anidado.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from ablacion_wavelet import ic, metrica, remuestreos          # noqa: E402
from clasificacion_base import META, SALIDA, loeo, modelos, por_ecografia  # noqa: E402

warnings.filterwarnings("ignore")
CLIN = ["n_foliculos", "densidad_x1e4px", "frac_area_foliculos", "dominancia_max", "diam_eq_rel_medio"]


def con_grilla(nombre):
    if nombre == "random_forest":
        pipe = make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                    random_state=0, n_jobs=1))
        grid = {"randomforestclassifier__max_depth": [3, 6, None],
                "randomforestclassifier__min_samples_leaf": [2, 5]}
    else:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(max_iter=400, random_state=0))
        grid = {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
                "mlpclassifier__alpha": [1e-3, 1e-1, 1.0]}
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=0)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, refit=True, error_score=np.nan, n_jobs=2)


def loeo_grid(df, cols, nombre, registro):
    out = []
    for e in df["ecografia_id"].unique():
        te = df[df["ecografia_id"] == e]
        tr = df[df["ecografia_id"] != e]
        gs = con_grilla(nombre).fit(tr[cols], tr["y"], groups=tr["ecografia_id"])
        registro.append({k.split("__")[1]: str(v) for k, v in gs.best_params_.items()})
        out.append(por_ecografia(gs.predict_proba(te[cols])[:, 1], te))
    return pd.concat(out)


def main():
    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    dv = df[df.fuente == "dv"].reset_index(drop=True)
    completas = [c for c in df.columns if c not in META + ["y", "area_roi_px"]]
    filas, elegidas = [], []
    for nombre, hacer in modelos().items():
        for fn, cols in (("completas", completas), ("clinicas5", CLIN)):
            fijo = loeo(dv, cols, hacer, 40).sort_index()
            reg = []
            grid = loeo_grid(dv, cols, nombre, reg).sort_index()
            print(f"  listo {nombre} {fn}", flush=True)
            y = fijo["y"].values
            P = {"fijo": fijo["p"].values, "grid": grid["p"].values}
            idxs = list(remuestreos(y, np.random.default_rng(0)))
            M = {k: [metrica(y[i], P[k][i]) for i in idxs] for k in P}
            for k in P:
                pt = metrica(y, P[k])
                fila = dict(modelo=nombre, entrada=fn, hiperparametros=k, n_eco=len(y), n_sop=int(y.sum()))
                for m in ("acc", "auc", "sens", "espec"):
                    _, lo, hi = ic([r[m] for r in M[k]])
                    fila[m] = round(pt[m], 3)
                    if m in ("acc", "auc"):
                        fila[m + "_ic"] = f"[{lo:.2f}, {hi:.2f}]"
                filas.append(fila)
            for m in ("acc", "auc"):
                d = [a[m] - b[m] for a, b in zip(M["grid"], M["fijo"])]
                _, lo, hi = ic(d)
                filas.append(dict(modelo=nombre, entrada=fn, hiperparametros=f"dif_{m}(grid-fijo)",
                                  **{m: round(metrica(y, P["grid"])[m] - metrica(y, P["fijo"])[m], 3),
                                     m + "_ic": f"[{lo:.2f}, {hi:.2f}]"}))
            r = pd.DataFrame(reg)
            for c in r.columns:
                for v, n in r[c].value_counts().items():
                    elegidas.append(dict(modelo=nombre, entrada=fn, parametro=c, valor=v, veces_elegido=int(n)))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    res, eleg = pd.DataFrame(filas), pd.DataFrame(elegidas)
    res.to_csv(SALIDA / "gridsearch_anidado.csv", index=False)
    eleg.to_csv(SALIDA / "gridsearch_elegidos.csv", index=False)
    print(res.to_string(index=False))
    print("\nCombinaciones elegidas por el loop interno (de 50 folds):")
    print(eleg.to_string(index=False))


if __name__ == "__main__":
    main()
