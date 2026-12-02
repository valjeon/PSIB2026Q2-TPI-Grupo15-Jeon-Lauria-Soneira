"""Línea base de clasificación SOP vs sana con validación por ECOGRAFÍA.

Entrada : exploracion/reports/caracteristicas_finales.csv (wavelet_pca.py extraer)
Modelos : random forest (aprendizaje automático clásico) y MLP (red neuronal), ambos en un
          Pipeline (imputación por mediana -> estandarizado -> modelo), todo ajustado solo
          con el entrenamiento de cada fold.
Unidad  : la ecografía. Se deja afuera una ecografía entera (todas sus imágenes) por fold y
          la predicción de la ecografía es el promedio de las probabilidades de sus imágenes.
Para que las 8 ecografías de Kaggle (~200 imágenes cada una) no dominen el entrenamiento
frente a Dataverse (1-3 imágenes por paciente), se usan como máximo --max-img-eco imágenes
por ecografía (muestra fija, semilla 0).

Experimentos
  A) todas las ecografías (leave-one-ecografía-out), características completas
  B) solo Dataverse (leave-one-ecografía-out dentro de Dataverse)
  C) entre fuentes: Kaggle -> Dataverse y Dataverse -> Kaggle
  D) control de adquisición: lo mismo con SOLO area_roi_px
  Las características completas NO incluyen area_roi_px (variable de adquisición).

Uso
    python exploracion/anexo/clasificacion_base.py
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
SALIDA = ROOT / "exploracion" / "reports"
META = ["imagen", "ecografia_id", "fuente", "clase"]
warnings.filterwarnings("ignore")


def modelos():
    return {
        "random_forest": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                   random_state=0, n_jobs=-1)),
        "mlp": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=800,
                          early_stopping=False, random_state=0)),
    }


def muestrear(df, max_img, seed=0):
    partes = [g.sample(min(len(g), max_img), random_state=seed) for _, g in df.groupby("ecografia_id")]
    return pd.concat(partes)


def por_ecografia(prob, df):
    """Probabilidad media de SOP por ecografía y su etiqueta."""
    t = df.assign(p=prob).groupby("ecografia_id").agg(p=("p", "mean"), y=("y", "first"),
                                                       fuente=("fuente", "first"))
    return t


def metricas(t):
    y, p = t["y"].values, t["p"].values
    pred = (p >= 0.5).astype(int)
    sens = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
    espec = ((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    base = max(y.mean(), 1 - y.mean())            # predecir siempre la clase mayoritaria
    return dict(n_eco=len(y), n_sop=int(y.sum()), acc=(pred == y).mean(), sens=sens, espec=espec,
                auc=auc, baseline_acc=base)


def loeo(df, cols, hacer, max_img):
    """Leave-one-ecografía-out. Entrena con el resto (muestreado), predice la ecografía entera."""
    out = []
    ids = df["ecografia_id"].unique()
    for e in ids:
        te = df[df["ecografia_id"] == e]
        tr = muestrear(df[df["ecografia_id"] != e], max_img)
        if tr["y"].nunique() < 2:
            continue
        m = hacer().fit(tr[cols], tr["y"])
        out.append(por_ecografia(m.predict_proba(te[cols])[:, 1], te))
    return pd.concat(out)


def entre_fuentes(df, cols, hacer, origen, destino, max_img):
    tr = muestrear(df[df["fuente"] == origen], max_img)
    te = df[df["fuente"] == destino]
    m = hacer().fit(tr[cols], tr["y"])
    return por_ecografia(m.predict_proba(te[cols])[:, 1], te)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-img-eco", type=int, default=40)
    a = ap.parse_args()

    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    completas = [c for c in df.columns if c not in META + ["y", "area_roi_px"]]
    adq = ["area_roi_px"]
    filas = []
    for nombre, hacer in modelos().items():
        for cols_n, cols in (("caracteristicas", completas), ("solo_area_roi", adq)):
            exps = {
                "A_todas_LOEO": loeo(df, cols, hacer, a.max_img_eco),
                "B_solo_DV_LOEO": loeo(df[df.fuente == "dv"], cols, hacer, a.max_img_eco),
                "C1_Kaggle->DV": entre_fuentes(df, cols, hacer, "kaggle", "dv", a.max_img_eco),
                "C2_DV->Kaggle": entre_fuentes(df, cols, hacer, "dv", "kaggle", a.max_img_eco),
            }
            for exp, t in exps.items():
                filas.append(dict(modelo=nombre, entrada=cols_n, experimento=exp, **metricas(t)))
                if exp == "A_todas_LOEO":     # desglose por fuente dentro de A
                    for f in ("kaggle", "dv"):
                        tf = t[t.fuente == f]
                        filas.append(dict(modelo=nombre, entrada=cols_n,
                                          experimento=f"A_todas_LOEO[{f}]", **metricas(tf)))
            print(f"listo {nombre} / {cols_n}", flush=True)
    res = pd.DataFrame(filas).round(3)
    destino = SALIDA / "clasificacion_base.csv"
    res.to_csv(destino, index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    print(f"\n-> {destino}")


if __name__ == "__main__":
    main()
