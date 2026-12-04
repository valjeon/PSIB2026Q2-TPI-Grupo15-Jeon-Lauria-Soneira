"""Selección de la cantidad de características (k) por modelo y comparación de modelos.

Usa las características no redundantes de redundancia.py (reports/redundancia_grupos.csv) o,
si no existe, las 30 de clasificar.py. Solo Dataverse para elegir y entrenar.
  1. Puntaje F de cada característica (SelectKBest con las 50 ecografías): ranking descriptivo.
  2. Para cada modelo, GridSearchCV sobre las 50 ecografías elige k (validación cruzada de 5
     particiones). Solo se usa para decidir k.
  3. Validación interna: leave-one-out con ese k fijo. En cada vuelta las k características se
     vuelven a elegir con las 49 de entrenamiento. Es la AUC con la que se comparan los modelos.
     Sesgo leve: el k se eligió mirando las 50 ecografías.
  4. Validación externa: modelo entrenado con las 50 (k fijo) y probado en Kaggle.
  5. Diferencia pareada de AUC interna entre cada par de modelos (mismo remuestreo de ecografías).

Las AUC del grid search (paso 2) no se reportan: son el máximo entre varios k.

Salidas (en reports/):
  seleccion_f.csv              puntaje F y p de cada característica
  seleccion_k_grid.csv         AUC interna de cada k por modelo (solo para elegir)
  seleccion_k_resultados.csv   AUC interna y externa por modelo, con IC 95 %
  seleccion_k_diferencias.csv  diferencia pareada de AUC interna entre modelos

Uso, desde la raíz del repo:
  python exploracion/seleccion_k.py
  python exploracion/seleccion_k.py --rapido    # menos árboles y remuestreos, para probar
"""
import argparse
import itertools
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import caracteristicas, crear_modelo, diferencia_pareada, intervalos, metricas

warnings.filterwarnings("ignore")

MODELOS = ["regresion_logistica_bal", "random_forest_bal", "mlp"]
# la logística y el random forest ya compensan el desbalance con class_weight: umbral 0,5;
# el MLP no, así que usa la proporción de SOP del entrenamiento
REGLA = {"regresion_logistica_bal": "0.5", "random_forest_bal": "0.5", "mlp": "prevalencia"}
KS = [3, 5, 10, 15]          # se agrega también "todas"


def buscador(nombre, ks, n_arboles, semilla):
    """GridSearchCV que elige k para un modelo; la selección va dentro del pipeline (sin fuga)."""
    pipe = crear_modelo(nombre, n_arboles, semilla)
    pipe.steps.insert(1, ("selector", SelectKBest(f_classif)))     # después del imputer
    return GridSearchCV(pipe, {"selector__k": ks}, scoring="roc_auc", n_jobs=-1,
                        cv=StratifiedKFold(5, shuffle=True, random_state=semilla))


def elegidas(gs, feats):
    """Nombres de las características que eligió el mejor modelo de un GridSearchCV."""
    sel = gs.best_estimator_.named_steps["selector"]
    return [f for f, ok in zip(feats, sel.get_support()) if ok]


def umbrales(regla, y):
    """Umbral de cada vuelta del leave-one-out (prevalencia: sin contar la ecografía de prueba)."""
    if regla == "0.5":
        return np.full(len(y), 0.5)
    return (y.sum() - y) / (len(y) - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="reports/caracteristicas_grupos.csv")
    ap.add_argument("--imagenes", default="reports/caracteristicas_imagenes.csv")
    ap.add_argument("--redundancia", default="reports/redundancia_grupos.csv")
    ap.add_argument("--salida", default="reports")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--holdout", action="store_true",
                    help="separa 3 SOP + 3 sanas de Dataverse como prueba y no usa Kaggle")
    a = ap.parse_args()
    n_arboles, n_boot = (100, 200) if a.rapido else (300, 2000)
    rng = np.random.default_rng(a.semilla)

    grupos, imagenes = pd.read_csv(a.grupos), pd.read_csv(a.imagenes)
    dv = grupos[grupos.fuente == "dv"].reset_index(drop=True)
    kg = imagenes[imagenes.fuente == "kaggle"].reset_index(drop=True)
    if a.holdout:
        # 3 SOP y 3 sanas al azar (fijas con la semilla) quedan afuera de todo el entrenamiento
        r = np.random.default_rng(a.semilla)
        prueba = np.r_[r.choice(np.where(dv.label == 1)[0], 3, replace=False),
                       r.choice(np.where(dv.label == 0)[0], 3, replace=False)]
        test = dv.iloc[prueba].reset_index(drop=True)
        dv = dv.drop(index=prueba).reset_index(drop=True)
        print("Ecografías de prueba:", test.grupo.tolist())
    if os.path.exists(a.redundancia):
        red = pd.read_csv(a.redundancia)
        feats = red[red.conservada].caracteristica.tolist()
    else:
        print("No encontré", a.redundancia, "-> uso las 30 características")
        feats = [c for c in caracteristicas(grupos) if not c.startswith("wav_")]
    X, y = dv[[f + "_med" for f in feats]].values, dv.label.values
    ks = [k for k in KS if k < len(feats)] + [len(feats)]
    print(f"{len(y)} ecografías ({y.sum()} SOP), {len(feats)} características, k en {ks}")
    os.makedirs(a.salida, exist_ok=True)

    # 1. puntaje F con las 50 (descriptivo: no se usa para evaluar)
    F, p = f_classif(SimpleImputer(strategy="median").fit_transform(X), y)
    tabla_f = (pd.DataFrame({"caracteristica": feats, "F": F.round(2), "p": p.round(4)})
               .sort_values("F", ascending=False))
    tabla_f.to_csv(os.path.join(a.salida, "seleccion_f.csv"), index=False)
    print("\nPuntaje F (10 primeras):\n" + tabla_f.head(10).to_string(index=False))

    filas, grid, P = [], [], {}
    for nombre in MODELOS:
        regla = REGLA[nombre]
        print(f"\n{nombre}...", flush=True)

        # 2. k elegido con las 50 (grid search con 5 particiones)
        gs = buscador(nombre, ks, n_arboles, a.semilla).fit(X, y)
        k_final, f_final = gs.best_params_["selector__k"], elegidas(gs, feats)
        grid += [dict(modelo=nombre, k=k, auc_cv=round(s, 3))
                 for k, s in zip(ks, gs.cv_results_["mean_test_score"])]
        print(f"  k = {k_final}: {f_final}")

        # 3. validación interna: leave-one-out con k fijo. clone copia el pipeline con ese k
        # sin entrenar, así que el selector vuelve a elegir las características con las 49
        p_int = np.zeros(len(y))
        for i in range(len(y)):
            tr = np.arange(len(y)) != i
            m = clone(gs.best_estimator_).fit(X[tr], y[tr])
            p_int[i] = m.predict_proba(X[i:i + 1])[0, 1]
        u_int = umbrales(regla, y)
        u_int = umbrales(regla, y)
        P[nombre] = (p_int, u_int)     # se guardan para la diferencia pareada entre modelos

        # 4. validación externa: gs.best_estimator_ ya está entrenado con todo el entrenamiento
        if a.holdout:
            val_ext = "prueba_Dataverse"
            eco = pd.DataFrame({"y": test.label.values, "p": gs.predict_proba(
                test[[f + "_med" for f in feats]].values)[:, 1]})
        else:
            val_ext = "externa_Kaggle"
            eco = (kg[["grupo", "label"]].assign(p=gs.predict_proba(kg[feats].values)[:, 1])
                   .groupby("grupo").agg(y=("label", "first"), p=("p", "median")))
        u_ext = 0.5 if regla == "0.5" else y.mean()   # umbral para las ecografías de prueba

        for val, yy, pp, uu in (("interna", y, p_int, u_int),
                                (val_ext, eco.y.values, eco.p.values,
                                 np.full(len(eco), u_ext))):
            fila = dict(modelo=nombre, umbral=regla, k_final=k_final, validacion=val, n=len(yy))
            fila.update({m: round(v, 3) for m, v in metricas(yy, pp, uu).items()})
            fila.update(intervalos(yy, pp, uu, n_boot, rng))
            filas.append(fila)
        print(f"  AUC interna = {filas[-2]['auc']} {filas[-2]['auc_ic']}")

    # 5. diferencia pareada entre modelos (AUC interna)
    dif = []
    for m1, m2 in itertools.combinations(MODELOS, 2):
        d = diferencia_pareada(y, *P[m1], *P[m2], n_boot, rng)
        dif.append(dict(modelo_a=m1, modelo_b=m2, **d))

    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(a.salida, "seleccion_k_resultados.csv"), index=False)
    pd.DataFrame(grid).to_csv(os.path.join(a.salida, "seleccion_k_grid.csv"), index=False)
    dif = pd.DataFrame(dif)
    dif.to_csv(os.path.join(a.salida, "seleccion_k_diferencias.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nResultados:\n" + res[["modelo", "k_final", "validacion", "auc", "auc_ic",
                                   "sens", "espec"]].to_string(index=False))
    print("\nDiferencia pareada de AUC interna (a - b); si el IC incluye 0, no hay evidencia:\n"
          + dif[["modelo_a", "modelo_b", "auc", "auc_ic", "auc_incluye_0"]].to_string(index=False))


if __name__ == "__main__":
    main()