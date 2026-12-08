"""Elimina características redundantes según la correlación de Spearman entre ellas.

Usa las características de clasificar.py (una fila por ecografía, las 50 de Dataverse); con
--wavelet suma las 20 wavelet. NO mira la clase (SOP/sana), así que no agrega sesgo de
selección aunque incluya las ecografías que después se usan como prueba.
  1. correlación de Spearman entre cada par de características;
  2. agrupa con enlace completo: dentro de un grupo, TODOS los pares tienen |r| >= umbral;
  3. deja una característica por grupo: la de PREFERIDAS si hay alguna (criterio conceptual) o,
     si no, la más correlacionada en promedio con el resto del grupo (la que mejor lo representa).
seleccion_k.py lee la lista de conservadas de redundancia_grupos.csv.

Salidas (en --salida, por defecto reports/):
  redundancia_spearman.csv     matriz de correlación
  redundancia_grupos.csv       grupo de cada característica y si se conserva
  redundancia_spearman.png     matriz ordenada por grupos

Uso, desde la raíz del repo:
  python exploracion/redundancia.py
  python exploracion/redundancia.py --umbral 0.8
  python exploracion/redundancia.py --wavelet --salida reports/wavelet
"""
import argparse
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar import caracteristicas

# si quedan en un grupo con otras, se conservan estas (elegidas por interpretación, no por AUC)
PREFERIDAS = ["n_foliculos", "frac_area_foliculos", "ratio_brillo_fol_estroma",
              "ratio_ejes_medio", "diam_eq_rel_medio", "contraste_interfaz_medio"]


# numero de grupo de cada característica; en cada grupo todos los pares tienen |r| >= umbral
def agrupar(C, umbral):
    D = 1 - C.abs().fillna(0).values      # distancia: 0 = correlación perfecta
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="complete")
    return pd.Series(fcluster(Z, t=1 - umbral, criterion="distance"), index=C.index)


# caracteristica que se conserva de un grupo: la preferida si hay alguna, o la más correlacionada en promedio con el resto
def representante(miembros, C):
    pref = [m for m in PREFERIDAS if m in miembros]
    if pref:
        return pref[0]
    if len(miembros) == 1:
        return miembros[0]
    sub = C.loc[miembros, miembros].abs()
    return (sub.sum() - 1).idxmax()        # mayor correlación media con el resto (sin la diagonal)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="reports/caracteristicas_grupos.csv")
    ap.add_argument("--salida", default="reports")
    ap.add_argument("--umbral", type=float, default=0.9)
    ap.add_argument("--wavelet", action="store_true", help="incluye las 20 características wavelet")
    a = ap.parse_args()

    tabla = pd.read_csv(a.grupos)
    dv = tabla[tabla.fuente == "dv"]
    feats = [c for c in caracteristicas(tabla) if a.wavelet or not c.startswith("wav_")]
    C = dv[[f + "_med" for f in feats]].corr(method="spearman")
    C.index = C.columns = feats

    grupo = agrupar(C, a.umbral)
    filas = []
    for g, miembros in grupo.groupby(grupo):
        miembros = list(miembros.index)
        rep = representante(miembros, C)
        for m in miembros:
            filas.append(dict(grupo=g, caracteristica=m, conservada=m == rep,
                              r_con_conservada=round(C.loc[m, rep], 3)))
    res = pd.DataFrame(filas).sort_values(["grupo", "conservada"], ascending=[True, False])

    os.makedirs(a.salida, exist_ok=True)
    C.round(3).to_csv(os.path.join(a.salida, "redundancia_spearman.csv"))
    res.to_csv(os.path.join(a.salida, "redundancia_grupos.csv"), index=False)

    # figura: matriz ordenada por grupo, para que los bloques redundantes queden juntos
    orden = res.caracteristica.tolist()
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(C.loc[orden, orden], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(orden)), orden, rotation=90, fontsize=7)
    ax.set_yticks(range(len(orden)), orden, fontsize=7)
    fig.colorbar(im, ax=ax, label="correlación de Spearman")
    ax.set_title(f"Correlación entre características (grupos con |r| ≥ {a.umbral})")
    fig.tight_layout()
    fig.savefig(os.path.join(a.salida, "redundancia_spearman.png"), dpi=150)

    conservadas = res[res.conservada].caracteristica.tolist()
    print(f"{len(feats)} características -> {len(conservadas)} (umbral |r| >= {a.umbral})\n")
    for g, sub in res.groupby("grupo"):
        if len(sub) > 1:
            quitadas = ", ".join(f"{c} ({r:+.2f})" for c, r in
                                 zip(sub.caracteristica[~sub.conservada], sub.r_con_conservada[~sub.conservada]))
            print(f"  se queda {sub.caracteristica[sub.conservada].iloc[0]:26s} se quitan: {quitadas}")
    print("\nConservadas:", conservadas)


if __name__ == "__main__":
    main()