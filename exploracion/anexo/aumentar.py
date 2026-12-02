"""Data augmentation y su efecto sobre la evaluación (tres condiciones).

Subcomandos
  generar     : crea K variantes de cada imagen del conjunto de entrenamiento y recalcula con el
                pipeline final todas sus características (segmentación + texturas + wavelet).
                Guarda exploracion/reports/caracteristicas_aumentadas.csv.
  experimento : compara, con random forest y MLP,
      a) sin_aug          : leave-one-ecografía-out, solo imágenes originales
      b) aug_bien         : leave-one-ecografía-out; el entrenamiento suma las variantes de las
                            ecografías de entrenamiento; la ecografía de prueba NO se aumenta
      c0) imagen_sin_aug  : validación cruzada 5-fold POR IMAGEN, solo originales (Kaggle ya
                            viene aumentado: variantes de una ecografía caen a ambos lados)
      c1) imagen_con_aug  : validación cruzada 5-fold POR IMAGEN con originales + variantes
                            (aumentar antes de separar: la fuga clásica)

Transformaciones (no distorsionan folículos ni la textura del speckle): giro horizontal,
rotación de ±8°, zoom de 0,9 a 1,1 y cambio leve de brillo/contraste. No se usa ruido, desenfoque
ni deformación elástica porque alteran la textura y la forma que medimos.

Uso
    python exploracion/anexo/aumentar.py generar
    python exploracion/anexo/aumentar.py experimento
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
ROOT = AQUI.parent.parent
sys.path.insert(0, str(ROOT / "procesamiento"))
SALIDA = ROOT / "exploracion" / "reports"

from clasificacion_base import META, loeo, modelos, muestrear, por_ecografia   # noqa: E402
from preprocesamiento import leer                                              # noqa: E402
from segmentacion import segment_detalle                                       # noqa: E402
from texturas import caracteristicas                                           # noqa: E402
from wavelet_pca import PIPELINE, caracteristicas_wavelet                      # noqa: E402
from ablacion_wavelet import B, ic, metrica, remuestreos                       # noqa: E402

MAX_IMG = 40
K_VARIANTES = 4
SEED = 0


def variante(img, rng):
    """Una versión aumentada de la imagen (array HxWxC o HxW)."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
    ang = rng.uniform(-8, 8)
    zoom = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, zoom)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alfa, beta = rng.uniform(0.85, 1.15), rng.uniform(-10, 10)
    return np.clip(img.astype(np.float32) * alfa + beta, 0, 255).astype(np.uint8)


def procesar_variante(args):
    fila, k, idx = args
    try:
        rng = np.random.default_rng([SEED, idx, k])
        img = variante(leer(ROOT / fila["imagen"]), rng)
        d = segment_detalle(img, **PIPELINE)
        c = caracteristicas(d)
        c.update(caracteristicas_wavelet(d["base"], d["roi"]))
    except Exception as e:
        print(f"  fallo {fila['imagen']} v{k}: {e}", file=sys.stderr)
        return None
    return {**{m: fila[m] for m in META}, "variante": k, **c}


def cmd_generar(a):
    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    # Mismo conjunto de imágenes que usa el entrenamiento (clasificacion_base.muestrear)
    pool = muestrear(df, MAX_IMG)
    tareas = [(r, k, i) for i, (_, r) in enumerate(pool.iterrows()) for k in range(1, a.k + 1)]
    print(f"{len(pool)} imágenes originales x {a.k} variantes = {len(tareas)}")
    with Pool(a.procesos) as p:
        res = [r for r in p.imap(procesar_variante, tareas, chunksize=8) if r]
    out = pd.DataFrame(res)
    destino = SALIDA / "caracteristicas_aumentadas.csv"
    out.to_csv(destino, index=False)
    print(f"{len(out)} variantes -> {destino}")


# ---------------------------------------------------------------- experimento
def loeo_aug(df, aug, cols, hacer):
    """Leave-one-ecografía-out; el entrenamiento suma variantes, la prueba no se aumenta."""
    out = []
    for e in df["ecografia_id"].unique():
        te = df[df["ecografia_id"] == e]
        tr = muestrear(df[df["ecografia_id"] != e], MAX_IMG)
        va = aug[aug["ecografia_id"] != e]
        va = va[va["imagen"].isin(tr["imagen"])]            # solo variantes de lo que se entrena
        tr = pd.concat([tr, va], ignore_index=True)
        if tr["y"].nunique() < 2:
            continue
        m = hacer().fit(tr[cols], tr["y"])
        out.append(por_ecografia(m.predict_proba(te[cols])[:, 1], te))
    return pd.concat(out)


def cv_por_imagen(d, cols, hacer):
    """5-fold estratificado por IMAGEN (ignora a qué ecografía pertenece): la fuga a evaluar."""
    p = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(d[cols], d["y"]):
        p[te] = hacer().fit(d.iloc[tr][cols], d["y"].iloc[tr]).predict_proba(d.iloc[te][cols])[:, 1]
    return p


def main_experimento():
    df = pd.read_csv(SALIDA / "caracteristicas_finales.csv")
    df["y"] = (df["clase"] == "sop").astype(int)
    aug = pd.read_csv(SALIDA / "caracteristicas_aumentadas.csv")
    aug["y"] = (aug["clase"] == "sop").astype(int)
    cols = [c for c in df.columns if c not in META + ["y", "area_roi_px"]]
    pool = muestrear(df, MAX_IMG)
    filas, dif = [], []
    for nombre, hacer in modelos().items():
        for exp, sub, subaug in (("A_todas", df, aug), ("B_solo_DV", df[df.fuente == "dv"],
                                                        aug[aug.fuente == "dv"])):
            a = loeo(sub, cols, hacer, MAX_IMG).sort_index()
            print(f"  listo {nombre} {exp} sin_aug", flush=True)
            b = loeo_aug(sub, subaug, cols, hacer).sort_index()
            print(f"  listo {nombre} {exp} aug_bien", flush=True)
            y = a["y"].values
            P = {"sin_aug": a["p"].values, "aug_bien": b["p"].values}
            idxs = list(remuestreos(y, np.random.default_rng(0)))
            M = {k: [metrica(y[i], P[k][i]) for i in idxs] for k in P}
            for cn in P:
                punto = metrica(y, P[cn])
                fila = dict(modelo=nombre, experimento=exp, condicion=cn, nivel="ecografia",
                            n=len(y), n_sop=int(y.sum()))
                for m in ("acc", "auc", "sens", "espec"):
                    _, lo, hi = ic([r[m] for r in M[cn]])
                    fila[m] = round(punto[m], 3)
                    fila[f"{m}_ic"] = f"[{lo:.2f}, {hi:.2f}]"
                filas.append(fila)
            for m in ("acc", "auc"):
                d = [x[m] - z[m] for x, z in zip(M["aug_bien"], M["sin_aug"])]
                _, lo, hi = ic(d)
                dif.append(dict(modelo=nombre, experimento=exp, metrica=m,
                                aug_bien_menos_sin_aug=round(
                                    metrica(y, P["aug_bien"])[m] - metrica(y, P["sin_aug"])[m], 3),
                                ic95=f"[{lo:.2f}, {hi:.2f}]", incluye_cero=lo <= 0 <= hi))
            # c) validación por imagen (fuga)
            po = pool if exp == "A_todas" else pool[pool.fuente == "dv"]
            for cn, d in (("imagen_sin_aug", po),
                          ("imagen_con_aug", pd.concat(
                              [po, subaug[subaug["imagen"].isin(po["imagen"])]], ignore_index=True))):
                p = cv_por_imagen(d.reset_index(drop=True), cols, hacer)
                mm = metrica(d["y"].values, p)
                filas.append(dict(modelo=nombre, experimento=exp, condicion=cn, nivel="imagen",
                                  n=len(d), n_sop=int(d["y"].sum()), acc=round(mm["acc"], 3),
                                  auc=round(mm["auc"], 3), sens=round(mm["sens"], 3),
                                  espec=round(mm["espec"], 3)))
                print(f"  listo {nombre} {exp} {cn}", flush=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    r, d = pd.DataFrame(filas), pd.DataFrame(dif)
    r.to_csv(SALIDA / "augmentation_resultados.csv", index=False)
    d.to_csv(SALIDA / "augmentation_diferencias.csv", index=False)
    print("\n== Resultados")
    print(r.to_string(index=False))
    print("\n== Diferencia aug_bien - sin_aug (por ecografía, mismo remuestreo)")
    print(d.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generar")
    g.add_argument("--k", type=int, default=K_VARIANTES)
    g.add_argument("--procesos", type=int, default=None)
    sub.add_parser("experimento")
    a = ap.parse_args()
    cmd_generar(a) if a.cmd == "generar" else main_experimento()
