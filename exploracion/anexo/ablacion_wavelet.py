"""Intervalos de confianza (bootstrap por ecografía) y ablación de las características wavelet.

Compara, con los dos modelos (random forest y MLP) y validación leave-one-ecografía-out:
  sin_wavelet : solo las características de texturas.py (sin wav_* ni area_roi_px)
  solo_wavelet: solo las características wav_* (energía y entropía por subbanda)
  completas   : texturas.py + wavelet
Experimentos: A (las 58 ecografías) y B (solo Dataverse, 50 pacientes).

Bootstrap: 2000 remuestreos de ECOGRAFÍAS (no de imágenes), estratificado por clase para
conservar la cantidad de SOP y sanas. Para cada métrica se informa la mediana y el intervalo
percentil 2,5-97,5. Además, la diferencia (completas - sin_wavelet) con el MISMO remuestreo:
si su intervalo incluye al 0, no hay evidencia de que wavelet aporte.

Uso
    python exploracion/anexo/ablacion_wavelet.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from clasificacion_base import META, SALIDA, loeo, modelos   # noqa: E402

B = 2000
MAX_IMG = 40


def metrica(y, p):
    pred = (p >= 0.5).astype(int)
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    return dict(acc=(pred == y).mean(), auc=auc,
                sens=((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1),
                espec=((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))


def remuestreos(y, rng):
    """Índices bootstrap estratificados por clase (B remuestreos)."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(B):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def ic(v):
    v = np.array(v, float)
    v = v[~np.isnan(v)]
    return np.median(v), np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    wav = [c for c in df.columns if c.startswith("wav_")]
    tex = [c for c in df.columns if c not in META + ["y", "area_roi_px"] + wav]
    conjuntos = {"sin_wavelet": tex, "solo_wavelet": wav, "completas": tex + wav}
    print(f"{len(tex)} características de textura, {len(wav)} de wavelet")

    filas, dif = [], []
    for nombre, hacer in modelos().items():
        for exp, sub in (("A_todas_LOEO", df), ("B_solo_DV_LOEO", df[df.fuente == "dv"])):
            pred = {}
            for cn, cols in conjuntos.items():
                pred[cn] = loeo(sub, cols, hacer, MAX_IMG).sort_index()
                print(f"  listo {nombre} {exp} {cn}", flush=True)
            y = pred["completas"]["y"].values
            P = {k: v["p"].values for k, v in pred.items()}
            rng = np.random.default_rng(0)
            idxs = list(remuestreos(y, rng))
            M = {k: [metrica(y[i], P[k][i]) for i in idxs] for k in P}
            for cn in P:
                fila = dict(modelo=nombre, experimento=exp, entrada=cn,
                            n_eco=len(y), n_sop=int(y.sum()))
                punto = metrica(y, P[cn])
                for m in ("acc", "auc", "sens", "espec"):
                    med, lo, hi = ic([r[m] for r in M[cn]])
                    fila[m] = round(punto[m], 3)
                    fila[f"{m}_ic"] = f"[{lo:.2f}, {hi:.2f}]"
                filas.append(fila)
            for m in ("acc", "auc"):
                d = [a[m] - b[m] for a, b in zip(M["completas"], M["sin_wavelet"])]
                med, lo, hi = ic(d)
                dif.append(dict(modelo=nombre, experimento=exp, metrica=m,
                                diferencia_completas_menos_sin_wavelet=round(
                                    metrica(y, P["completas"])[m] - metrica(y, P["sin_wavelet"])[m], 3),
                                ic95=f"[{lo:.2f}, {hi:.2f}]", incluye_cero=lo <= 0 <= hi))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    r = pd.DataFrame(filas)
    d = pd.DataFrame(dif)
    r.to_csv(SALIDA / "ablacion_wavelet.csv", index=False)
    d.to_csv(SALIDA / "ablacion_wavelet_diferencias.csv", index=False)
    print("\n== Métricas con IC95% (bootstrap por ecografía)")
    print(r.to_string(index=False))
    print("\n== Diferencia completas - sin_wavelet (mismo remuestreo)")
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
