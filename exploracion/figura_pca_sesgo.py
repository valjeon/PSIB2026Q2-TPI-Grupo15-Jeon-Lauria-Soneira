"""Figura de PCA para ver el sesgo por fuente (análisis exploratorio, no un clasificador).

Proyecta a 2 componentes las mismas características que usa el clasificador,
a partir de reports/caracteristicas_imagenes.csv, y grafica ese espacio coloreado por fuente, 
por clase y por ecografía de Kaggle.
La PCA se ajusta con todas las imágenes, sirve para ver el sesgo, no para evaluar un modelo.

Uso (desde la raíz del repo):
    python exploracion/figura_pca_sesgo.py
Salida: reports/pca_fuente_vs_clase.png y, por pantalla, los AUC de PC1 y PC2 y las variables con más peso en PC1."""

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
from clasificar import EXCLUIR

META = {"path", "clase", "label", "grupo", "fuente"}    # columnas descriptivas
                                                        # NO son características

def auc(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagenes", default="reports/caracteristicas_imagenes.csv")
    ap.add_argument("--salida", default="reports/pca_fuente_vs_clase.png")
    a = ap.parse_args()
    df = pd.read_csv(a.imagenes)    # fila por imagen
    # se usan las mismas características que el clasificador
    # quedan solo las columnas con características numéricas, no descriptivas ni de wavelet
    cols = [c for c in df.columns if c not in META | EXCLUIR and not c.startswith("wav_")
            and pd.api.types.is_numeric_dtype(df[c])]
    X = df[cols]
    X = X.fillna(X.median())    # valores faltantes (NaN), se reemplazan por la mediana
    Z = StandardScaler().fit_transform(X)   # media 0 y desvío 1 --> todas pesan lo mismo
    # PCA (2 componentes)
    pca = PCA(n_components=2, random_state=0).fit(Z)
    P = pca.transform(Z)    # coordenadas (PC1 y PC2) de cada imagen
    ev = pca.explained_variance_ratio_ * 100    # % de la varianza explicada por cada componente
    sop = (df["label"] == 1).values
    dv = (df["fuente"] == "dv").values

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    # colorear por fuente (Kaggle vs Dataverse)
    for m, color, nombre in ((~dv, "#1f77b4", "Kaggle"), (dv, "#d95f02", "Dataverse")):
        ax[0].scatter(P[m, 0], P[m, 1], s=12, alpha=0.55, c=color, label=f"{nombre} (n={m.sum()})")
    # colorear por clase (sana vs SOP)
    for m, color, nombre in ((~sop, "#2ca02c", "sana"), (sop, "#7b3294", "SOP")):
        ax[1].scatter(P[m, 0], P[m, 1], s=12, alpha=0.55, c=color, label=f"{nombre} (n={m.sum()})")
    ax[2].scatter(P[dv, 0], P[dv, 1], s=12, alpha=0.55, c="#999999", label="Dataverse")
    # un color distinto por cada ecografía original de Kaggle
    # todas las variaciones de una misma ecografía tienen el mismo color
    # las de Kaggle se muestran en gris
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

    # AUC de cada componente
    # muestra qué tan bien separa la fuente o la clase
    print(f"{len(cols)} características, {len(df)} imágenes -> {a.salida}")
    for j in range(2):
        print(f"AUC de PC{j + 1}: fuente {auc(dv.astype(int), P[:, j]):.3f} | clase {auc(sop.astype(int), P[:, j]):.3f}"
              f" | clase dentro de Kaggle {auc(sop[~dv].astype(int), P[~dv, j]):.3f}"
              f" | clase dentro de Dataverse {auc(sop[dv].astype(int), P[dv, j]):.3f}")
    # las 6 características con más peso en PC1
    cargas = pd.Series(pca.components_[0], index=cols).sort_values(key=abs, ascending=False).head(6).round(2)
    print("Variables que más pesan en PC1:\n" + cargas.to_string())


if __name__ == "__main__":
    main()
