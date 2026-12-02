"""PCA como reducción de dimensión DENTRO del Pipeline (se ajusta solo con el entrenamiento).

Compara, con random forest y MLP y validación leave-one-ecografía-out, las 55 características
(texturas + wavelet, sin area_roi_px) con y sin PCA previa:
  sin_pca : Imputer -> Scaler -> modelo
  pca_5   : Imputer -> Scaler -> PCA(5)  -> modelo
  pca_10  : Imputer -> Scaler -> PCA(10) -> modelo
Como la PCA está dentro del Pipeline, se reajusta en cada fold con las imágenes de
entrenamiento y la ecografía de prueba solo se proyecta (sin fuga).

Experimentos: A (58 ecografías) y B (solo Dataverse). Intervalos y diferencias con
bootstrap por ecografía (mismo esquema que ablacion_wavelet.py).

Uso
    python exploracion/anexo/pca_pipeline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from ablacion_wavelet import ic, metrica, remuestreos          # noqa: E402
from clasificacion_base import META, SALIDA, loeo              # noqa: E402

MAX_IMG = 40


def fabrica(modelo, k):
    """Pipeline con PCA(k) opcional (k=None: sin PCA)."""
    def hacer():
        pasos = [SimpleImputer(strategy="median"), StandardScaler()]
        if k:
            pasos.append(PCA(n_components=k, random_state=0))
        if modelo == "random_forest":
            pasos.append(RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", random_state=0, n_jobs=-1))
        else:
            pasos.append(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=800,
                                       random_state=0))
        return make_pipeline(*pasos)
    return hacer


def main():
    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    cols = [c for c in df.columns if c not in META + ["y", "area_roi_px"]]
    variantes = {"sin_pca": None, "pca_5": 5, "pca_10": 10}
    filas, dif = [], []
    for modelo in ("random_forest", "mlp"):
        for exp, sub in (("A_todas_LOEO", df), ("B_solo_DV_LOEO", df[df.fuente == "dv"])):
            pred = {}
            for vn, k in variantes.items():
                pred[vn] = loeo(sub, cols, fabrica(modelo, k), MAX_IMG).sort_index()
                print(f"  listo {modelo} {exp} {vn}", flush=True)
            y = pred["sin_pca"]["y"].values
            P = {k: v["p"].values for k, v in pred.items()}
            idxs = list(remuestreos(y, np.random.default_rng(0)))
            M = {k: [metrica(y[i], P[k][i]) for i in idxs] for k in P}
            for vn in P:
                punto = metrica(y, P[vn])
                fila = dict(modelo=modelo, experimento=exp, entrada=vn, n_eco=len(y), n_sop=int(y.sum()))
                for m in ("acc", "auc", "sens", "espec"):
                    _, lo, hi = ic([r[m] for r in M[vn]])
                    fila[m] = round(punto[m], 3)
                    fila[f"{m}_ic"] = f"[{lo:.2f}, {hi:.2f}]"
                filas.append(fila)
            for vn in ("pca_5", "pca_10"):
                for m in ("acc", "auc"):
                    d = [a[m] - b[m] for a, b in zip(M[vn], M["sin_pca"])]
                    _, lo, hi = ic(d)
                    dif.append(dict(modelo=modelo, experimento=exp, variante=vn, metrica=m,
                                    diferencia_vs_sin_pca=round(
                                        metrica(y, P[vn])[m] - metrica(y, P["sin_pca"])[m], 3),
                                    ic95=f"[{lo:.2f}, {hi:.2f}]", incluye_cero=lo <= 0 <= hi))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    r, d = pd.DataFrame(filas), pd.DataFrame(dif)
    r.to_csv(SALIDA / "pca_pipeline.csv", index=False)
    d.to_csv(SALIDA / "pca_pipeline_diferencias.csv", index=False)
    print("\n== Métricas con IC95%")
    print(r.to_string(index=False))
    print("\n== Diferencia PCA - sin PCA (mismo remuestreo)")
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
