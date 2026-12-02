"""Características finales (segmentación + GLCM + wavelet) y PCA como diagnóstico de sesgo.

Subcomandos
  extraer : corre el pipeline final (multi-Otsu 3 clases + Wiener 3x3, sin contraste,
            contraste_min=25) sobre todas las imágenes de splits2.csv y guarda
            exploracion/reports/caracteristicas_finales.csv con una fila por imagen:
            imagen, ecografia_id, fuente, clase, + características de texturas.py
            (incluye area_roi_px) + características wavelet (energía relativa y entropía
            por subbanda, db4, 3 niveles).
  pca     : proyecta las características a 2 componentes y grafica el MISMO espacio
            dos veces, coloreado por fuente (Kaggle/Dataverse) y por clase (sana/SOP).
            Es un análisis exploratorio (PCA ajustada con todo): sirve para ver el sesgo,
            no para evaluar un modelo. Para clasificar, PCA va dentro del Pipeline.

ecografia_id = columna 'grupo' de splits2.csv: 8 ecografías originales en Kaggle
(4 SOP, 4 sanas) y 50 pacientes en Dataverse (hasta 3 imágenes por paciente).

Uso (desde la raíz del repo)
    python exploracion/anexo/wavelet_pca.py extraer
    python exploracion/anexo/wavelet_pca.py pca
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pywt

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
ROOT = AQUI.parent.parent
sys.path.insert(0, str(ROOT / "procesamiento"))
SALIDA = ROOT / "exploracion" / "reports"

from segmentacion import segment_detalle          # noqa: E402
from texturas import caracteristicas              # noqa: E402

# Parámetros del pipeline final (ver informe): multi-Otsu + Wiener 3x3, sin contraste.
# Los umbrales de candidatos son los defaults de segment_detalle (pipeline final v2).
PIPELINE = dict(metodo="multiotsu", filtro="wiener3", contraste="ninguno")
WAVELET, NIVELES = "db4", 3


def _entropia_shannon(c, bins=32):
    """Entropía de Shannon (bits) del histograma de |coeficientes| de una subbanda."""
    h, _ = np.histogram(np.abs(c).ravel(), bins=bins)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def caracteristicas_wavelet(base, roi):
    """Energía relativa y entropía por subbanda de la DWT (db4, 3 niveles) del campo útil.

    Se recorta la caja del ROI y lo de afuera del abanico se rellena con la media interior,
    para que el borde del abanico no genere coeficientes grandes artificiales.
    Subbandas: aproximación A3 y detalles H (horizontal), V (vertical), D (diagonal) de los
    niveles 1 (más fino, donde vive el speckle) a 3 (más grueso).
    Energía relativa = energía de la subbanda / energía total de coeficientes (suma 1).
    """
    ys, xs = np.where(roi)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = base[y0:y1, x0:x1].astype(np.float32)
    r = roi[y0:y1, x0:x1]
    g = np.where(r, g, g[r].mean())
    g = g - g.mean()
    coef = pywt.wavedec2(g, WAVELET, level=NIVELES)   # [cA3, (cH3,cV3,cD3), (cH2..), (cH1..)]
    bandas = {"A3": coef[0]}
    for i, (h, v, d) in enumerate(coef[1:]):
        nivel = NIVELES - i
        bandas.update({f"H{nivel}": h, f"V{nivel}": v, f"D{nivel}": d})
    energias = {k: float((c ** 2).sum()) for k, c in bandas.items()}
    total = sum(energias.values()) or 1.0
    out = {}
    for k, c in bandas.items():
        out[f"wav_{k}_energia"] = energias[k] / total
        out[f"wav_{k}_entropia"] = _entropia_shannon(c)
    return out


def procesar(fila):
    """Una imagen -> fila de características (o None si falla)."""
    try:
        d = segment_detalle(ROOT / fila["path"], **PIPELINE)
        c = caracteristicas(d)
        c.update(caracteristicas_wavelet(d["base"], d["roi"]))
    except Exception as e:                               # una imagen mala no frena todo
        print(f"  fallo {fila['path']}: {e}", file=sys.stderr)
        return None
    fuente = "dv" if "/dv_" in fila["path"] else "kaggle"
    cab = dict(imagen=fila["path"], ecografia_id=int(fila["grupo"]), fuente=fuente,
               clase="sop" if fila["clase"] == "infected" else "sana")
    return {**cab, **c}


def cmd_extraer(a):
    with open(ROOT / a.splits, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    print(f"{len(filas)} imágenes; pipeline: {PIPELINE}")
    with Pool(a.procesos) as p:
        res = [r for r in p.imap(procesar, filas, chunksize=8) if r]
    SALIDA.mkdir(parents=True, exist_ok=True)
    destino = SALIDA / "caracteristicas_finales.csv"
    cols = list(res[0].keys())
    with open(destino, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(res)
    print(f"{len(res)} filas, {len(cols)} columnas -> {destino}")


def cmd_pca(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    meta = ["imagen", "ecografia_id", "fuente", "clase"]
    X = df.drop(columns=meta)
    X = X.loc[:, X.notna().mean() > 0.5]                 # sin columnas casi vacías
    X = X.fillna(X.median())                             # análisis exploratorio, no evaluación
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=0).fit(Z)
    P = pca.transform(Z)
    ev = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
    for k, (col, mapa, tit) in enumerate((
            ("fuente", {"kaggle": "#1f77b4", "dv": "#d95f02"}, "Coloreado por fuente"),
            ("clase", {"sana": "#2ca02c", "sop": "#7b3294"}, "Coloreado por clase"))):
        for val, color in mapa.items():
            m = (df[col] == val).values
            ax[k].scatter(P[m, 0], P[m, 1], s=9, alpha=0.5, c=color, label=f"{val} (n={m.sum()})")
        ax[k].set_title(tit)
        ax[k].set_xlabel(f"PC1 ({ev[0]:.1f}% de la varianza)")
        ax[k].legend(frameon=False, fontsize=8)
    # Tercer panel: cada ecografía original de Kaggle con su color (Dataverse en gris)
    mdv = (df["fuente"] == "dv").values
    ax[2].scatter(P[mdv, 0], P[mdv, 1], s=9, alpha=0.5, c="#999999", label="dv")
    for k, (eid, g) in enumerate(df[~mdv].groupby("ecografia_id")):
        ax[2].scatter(P[g.index, 0], P[g.index, 1], s=9, alpha=0.6, c=[plt.cm.tab10(k)],
                      label=f"Kaggle eco {eid} ({g['clase'].iloc[0]})")
    ax[2].set_title("Cada ecografía original de Kaggle")
    ax[2].set_xlabel(f"PC1 ({ev[0]:.1f}% de la varianza)")
    ax[2].legend(frameon=False, fontsize=7)
    ax[0].set_ylabel(f"PC2 ({ev[1]:.1f}% de la varianza)")
    fig.suptitle("PCA de las características: ¿separa la fuente o la clase?")
    fig.tight_layout()
    destino = SALIDA / "pca_fuente_vs_clase.png"
    fig.savefig(destino, dpi=150)
    print(f"{X.shape[1]} características, {len(df)} imágenes -> {destino}")

    # Cuánto separa cada variable (AUC de PC1 y PC2) la fuente y la clase
    from sklearn.metrics import roc_auc_score
    for col, pos in (("fuente", "dv"), ("clase", "sop")):
        y = (df[col] == pos).astype(int)
        for j in range(2):
            auc = roc_auc_score(y, P[:, j])
            print(f"AUC de PC{j + 1} para {col}={pos}: {max(auc, 1 - auc):.3f}")
    # La misma pregunta DENTRO de cada fuente: ¿PC1 separa la clase sin mezclar fuentes?
    for f in ("kaggle", "dv"):
        m = (df["fuente"] == f).values
        y = (df.loc[m, "clase"] == "sop").astype(int)
        auc = roc_auc_score(y, P[m, 0])
        print(f"AUC de PC1 para clase=sop dentro de {f}: {max(auc, 1 - auc):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extraer")
    e.add_argument("--splits", default="splits2.csv")
    e.add_argument("--procesos", type=int, default=None)
    sub.add_parser("pca")
    a = ap.parse_args()
    {"extraer": cmd_extraer, "pca": cmd_pca}[a.cmd](a)
