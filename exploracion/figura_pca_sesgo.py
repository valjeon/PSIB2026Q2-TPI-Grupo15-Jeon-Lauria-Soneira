"""Figura de PCA como diagnóstico del sesgo de fuente (análisis exploratorio, no un clasificador).

Toma la tabla por imagen de texturas.py (reports/caracteristicas_imagenes.csv), usa las MISMAS 30
características que el clasificador (sin áreas en píxeles) y proyecta a 2 componentes.
Grafica el mismo espacio tres veces: por fuente, por clase y por ecografía de Kaggle.
La PCA se ajusta con todas las imágenes: sirve para VER el sesgo, no para evaluar un modelo
(para clasificar, la PCA va dentro del Pipeline y se ajusta solo con el entrenamiento).

Uso (desde la raíz del repo)
    python exploracion/figura_pca_sesgo.py
Salida: reports/pca_fuente_vs_clase.png y, por pantalla, los AUC de PC1 y PC2.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import EXCLUIR  # noqa: E402

META = {"path", "clase", "label", "grupo", "fuente"}


def auc(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagenes", default="reports/caracteristicas_imagenes.csv")
    ap.add_argument("--salida", default="reports/pca_fuente_vs_clase.png")
    a = ap.parse_args()
    df = pd.read_csv(a.imagenes)
    cols = [c for c in df.columns if c not in META | EXCLUIR and not c.startswith("wav_")
            and pd.api.types.is_numeric_dtype(df[c])]
    X = df[cols]
    X = X.fillna(X.median())
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=0).fit(Z)
    P = pca.transform(Z)
    ev = pca.explained_variance_ratio_ * 100
    sop = (df["label"] == 1).values
    dv = (df["fuente"] == "dv").values

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    for m, color, nombre in ((~dv, "#1f77b4", "Kaggle"), (dv, "#d95f02", "Dataverse")):
        ax[0].scatter(P[m, 0], P[m, 1], s=12, alpha=0.55, c=color, label=f"{nombre} (n={m.sum()})")
    for m, color, nombre in ((~sop, "#2ca02c", "sana"), (sop, "#7b3294", "SOP")):
        ax[1].scatter(P[m, 0], P[m, 1], s=12, alpha=0.55, c=color, label=f"{nombre} (n={m.sum()})")
    ax[2].scatter(P[dv, 0], P[dv, 1], s=12, alpha=0.55, c="#999999", label="Dataverse")
    for k, g in enumerate(sorted(df.loc[~dv, "grupo"].unique())):
        m = (df["grupo"] == g).values & ~dv
        ax[2].scatter(P[m, 0], P[m, 1], s=12, alpha=0.65, c=[plt.cm.tab10(k)],
                      label=f"Kaggle eco {g} ({'SOP' if sop[m][0] else 'sana'})")
    for k, t in enumerate(("Por fuente", "Por clase", "Cada ecografía original de Kaggle")):
        ax[k].set_title(t)
        ax[k].set_xlabel(f"PC1 ({ev[0]:.1f}% de la varianza)")
        ax[k].legend(frameon=False, fontsize=7)
    ax[0].set_ylabel(f"PC2 ({ev[1]:.1f}% de la varianza)")
    fig.suptitle(f"PCA de las {len(cols)} características del clasificador: ¿separa la fuente o la clase?")
    fig.tight_layout()
    fig.savefig(a.salida, dpi=150)

    print(f"{len(cols)} características, {len(df)} imágenes -> {a.salida}")
    for j in range(2):
        print(f"AUC de PC{j + 1}: fuente {auc(dv.astype(int), P[:, j]):.3f} | clase {auc(sop.astype(int), P[:, j]):.3f}"
              f" | clase dentro de Kaggle {auc(sop[~dv].astype(int), P[~dv, j]):.3f}"
              f" | clase dentro de Dataverse {auc(sop[dv].astype(int), P[dv, j]):.3f}")
    cargas = pd.Series(pca.components_[0], index=cols).sort_values(key=abs, ascending=False).head(6).round(2)
    print("Variables que más pesan en PC1:\n" + cargas.to_string())


if __name__ == "__main__":
    main()
