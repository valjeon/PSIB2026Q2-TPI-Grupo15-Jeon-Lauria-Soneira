"""Data augmentation sobre el pipeline de selección de características (seleccion_k.py).

Mismas características que seleccion_k.py (las no redundantes de redundancia.py, una fila por
ecografía de Dataverse), mismos tres modelos y mismo k por modelo. Compara tres condiciones:
  sin_aug        : leave-one-ecografía-out, solo filas originales (es la validación interna de
                   seleccion_k.py, con las 50 ecografías).
  aug_bien       : leave-one-ecografía-out; el entrenamiento suma las variantes de las ecografías
                   de entrenamiento; la ecografía de prueba NO se aumenta.
  imagen_sin_aug : validación cruzada de 5 particiones por fila, solo originales.
  imagen_con_aug : la misma validación con originales + variantes, aumentando ANTES de separar
                   (las variantes de una misma ecografía caen a ambos lados: la fuga).
La selección de las k características va dentro del pipeline, así que se rehace en cada vuelta.

Las variantes (4 por imagen: giro, rotación ±8°, zoom 0,9-1,1, brillo y contraste leves; no se
usa ruido, desenfoque ni deformaciones porque alteran el speckle y la forma de los folículos) se
generan una vez con --generar: a cada imagen de Dataverse le aplica las transformaciones, la pasa
por el pipeline final (multi-Otsu + Wiener 3x3) y calcula sus características. El resultado,
exploracion/reports/caracteristicas_aumentadas.csv, ya está en el repo; --generar solo hace falta
para regenerarlo y necesita las imágenes de data/clean/.

Uso, desde la raíz del repo:
  python exploracion/aumentar_k.py --generar     # opcional: regenera las variantes
  python exploracion/aumentar_k.py
  python exploracion/aumentar_k.py --rapido      # menos árboles y remuestreos, para probar

Salidas (en --salida, por defecto reports/):
  augmentation_k_resultados.csv   AUC, sensibilidad y especificidad de cada condición
  augmentation_k_diferencias.csv  diferencia pareada aug_bien - sin_aug (IC 95 % por bootstrap)
"""
import argparse
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold

AQUI = Path(__file__).resolve().parent  
# AQUI es exploracion/ y ROOT la raíz del repo. Se agregan al path para poder importar
ROOT = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(ROOT / "procesamiento"))
# clasificar.py, seleccion_k.py (están en exploracion/) y preprocesamiento.py, segmentacion.py y
# texturas.py (están en procesamiento/).
from clasificar import crear_modelo, diferencia_pareada, intervalos, metricas
from seleccion_k import MODELOS, REGLA

warnings.filterwarnings("ignore")

PIPELINE = dict(metodo="multiotsu", filtro="wiener3", contraste="ninguno")   # el pipeline final
K_VARIANTES = 4  # variantes aumentadas por imagen 
SEED = 0 # semilla de las transformaciones aleatorias, para que se puedan regenerar igual


# ------------------------------------------------------------------ generar variantes
def variante(img, rng):
    """variante de la imagen que cambia en giro, rotación, zoom, brillo y contraste"""
    h, w = img.shape[:2]  # giro horizontal con probabilidad 0,5
    if rng.random() < 0.5:
        img = img[:, ::-1]
         # rotación de hasta ±8° y zoom de 0,9 a 1,1 alrededor del centro; lo que queda fuera se rellena con negro, como el fondo de las ecografías
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(0.9, 1.1))
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)  # cambio leve de contraste (alfa, multiplica) y de brillo (beta, suma); se recorta a [0, 255]
    alfa, beta = rng.uniform(0.85, 1.15), rng.uniform(-10, 10)
    return np.clip(img.astype(np.float32) * alfa + beta, 0, 255).astype(np.uint8)


def procesar_variante(args):
    #cada proceso importa lo suyo y la corrida normal (sin --generar) no necesita las imágenes
    from preprocesamiento import leer
    from segmentacion import segment_detalle
    from texturas import caracteristicas as carac_imagen, caracteristicas_wavelet
    fila, k, idx = args
    try:
        # semilla propia por imagen (idx) y por variante (k): el resultado no depende del orden ni de la cantidad de procesos
        rng = np.random.default_rng([SEED, idx, k])
        # aumenta la imagen cruda, la pasa por el pipeline final y recalcula todas las
        # características (morfológicas, GLCM y wavelet), como si fuera una imagen nueva
        d = segment_detalle(variante(leer(ROOT / fila["path"]), rng), **PIPELINE)
        c = carac_imagen(d)
        c.update(caracteristicas_wavelet(d["base"], d["roi"]))
    except Exception as e:                      # una imagen mala no frena todo
        print(f"  fallo {fila['path']} v{k}: {e}", file=sys.stderr)
        return None
    # ecografia_id es el grupo de la imagen original y sirve para que, en la validación, todas las variantes de una ecografía queden del mismo lado de la partición
    return {"imagen": fila["path"], "ecografia_id": int(fila["grupo"]),
            "fuente": "dv" if "/dv_" in fila["path"] else "kaggle",
            "clase": "sop" if fila["clase"] == "infected" else "sana", "variante": k, **c}


def generar(a):
    sp = pd.read_csv(a.splits)
    sp = sp[sp.path.str.contains(a.solo)].reset_index(drop=True)
    tareas = [(r, k, i) for i, (_, r) in enumerate(sp.iterrows()) for k in range(1, a.k + 1)]
     # una tarea por (imagen, variante) 
    print(f"{len(sp)} imágenes x {a.k} variantes = {len(tareas)}")
    with Pool(a.procesos) as p:
        res = [r for r in p.imap(procesar_variante, tareas, chunksize=8) if r]
    os.makedirs(os.path.dirname(a.variantes), exist_ok=True)
    pd.DataFrame(res).to_csv(a.variantes, index=False)
    print(f"{len(res)} variantes -> {a.variantes}")


def pipeline(nombre, k, n_arboles, semilla):
    # el selector (puntaje F) va dentro del pipeline, así se reajusta en cada vuelta usando solo
    # los datos de entrenamiento y no hay fuga por la selección
    pipe = crear_modelo(nombre, n_arboles, semilla)
    pipe.steps.insert(1, ("selector", SelectKBest(f_classif, k=k)))
    return pipe


def umbral(regla, y_entrenamiento):
    """0,5 para la logística y el random forest; proporción de SOP del entrenamiento para el MLP."""
    return 0.5 if regla == "0.5" else float(np.mean(y_entrenamiento))


def loeo(X, y, grupo, nombre, k, regla, n_arboles, semilla, X_aug=None, y_aug=None, g_aug=None):
    """Leave-one-ecografía-out. Si hay variantes, el entrenamiento suma las de las otras
    ecografías; la ecografía que se deja afuera nunca se aumenta."""
    p, u = np.zeros(len(y)), np.zeros(len(y))  # probabilidad y umbral de cada ecografía
    for i in range(len(y)):
        tr = grupo != grupo[i] # entrena con todas las demás ecografías
        Xt, yt = X[tr], y[tr]
        if X_aug is not None:
            va = g_aug != grupo[i]  # variantes de las otras ecografías, no de la que se deja afuera
            Xt, yt = np.r_[Xt, X_aug[va]], np.r_[yt, y_aug[va]]
        m = pipeline(nombre, k, n_arboles, semilla).fit(Xt, yt)
        p[i] = m.predict_proba(X[i:i + 1])[0, 1]  # la prueba usa solo la imagen original
        u[i] = umbral(regla, yt)   # el umbral también sale del entrenamiento 
    return p, u


def cv_por_fila(X, y, nombre, k, regla, n_arboles, semilla):
    """5 particiones estratificadas POR FILA (ignora a qué ecografía pertenece)."""
    p, u = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=semilla).split(X, y):
        m = pipeline(nombre, k, n_arboles, semilla).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
        u[te] = umbral(regla, y[tr])
    return p, u


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="reports/caracteristicas_grupos.csv")
    ap.add_argument("--redundancia", default="reports/redundancia_grupos.csv")
    ap.add_argument("--variantes", default="exploracion/reports/caracteristicas_aumentadas.csv")
    ap.add_argument("--resultados-k", default="reports/seleccion_k_resultados.csv",
                    help="de acá se toma el k elegido por modelo (si no existe, k = 3)")
    ap.add_argument("--salida", default="reports")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--generar", action="store_true",
                    help="solo genera las variantes y las guarda en --variantes (necesita data/clean/)")
    ap.add_argument("--splits", default="splits2.csv", help="con --generar: imágenes y grupos")
    ap.add_argument("--solo", default="/dv_", help="con --generar: solo las rutas que contienen esto")
    ap.add_argument("--k", type=int, default=K_VARIANTES, help="con --generar: variantes por imagen")
    ap.add_argument("--procesos", type=int, default=None, help="con --generar: procesos en paralelo")
    a = ap.parse_args()
    if a.generar:
        return generar(a)
       # --rapido baja árboles y remuestreos de bootstrap solo para probar que el script corre
    n_arboles, n_boot = (100, 200) if a.rapido else (300, 2000)
    rng = np.random.default_rng(a.semilla)  # el mismo generador se usa en todos los bootstrap

     # una fila por ecografía de Dataverse, con la mediana de las características de sus imágenes
    grupos = pd.read_csv(a.grupos)
    dv = grupos[grupos.fuente == "dv"].reset_index(drop=True)
     # solo las características que quedaron tras quitar redundancias (Spearman >= 0,9)
    feats = pd.read_csv(a.redundancia).query("conservada").caracteristica.tolist()
    X, y, g = dv[[f + "_med" for f in feats]].values, dv.label.values, dv.grupo.values

     # variantes ya calculadas (con --generar); se descartan las que no pertenecen a estas ecografías
    aug = pd.read_csv(a.variantes)
    aug = aug[(aug.fuente == "dv") & aug.ecografia_id.isin(g)].reset_index(drop=True)
    X_aug = aug[feats].values
    y_aug = (aug.clase == "sop").astype(int).values
    g_aug = aug.ecografia_id.values
    print(f"{len(y)} ecografías ({y.sum()} SOP), {len(feats)} características, "
          f"{len(aug)} variantes")

     # k por modelo: el que eligió seleccion_k.py en la validación interna; si no hay resultados, 3
    ks = {m: 3 for m in MODELOS}
    if os.path.exists(a.resultados_k):
        r = pd.read_csv(a.resultados_k)
        for m in MODELOS:
            fila = r[(r.modelo == m) & (r.validacion == "interna")]
            if len(fila):
                ks[m] = int(fila.k_final.iloc[0])
    print("k por modelo:", ks)

    filas, dif = [], []
    for nombre in MODELOS:
        k, regla = ks[nombre], REGLA[nombre]
        print(f"\n{nombre} (k = {k})...", flush=True)
         # 1) por ecografía: sin variantes y con variantes solo en el entrenamiento (sin fuga)
        p_s, u_s = loeo(X, y, g, nombre, k, regla, n_arboles, a.semilla)
        p_a, u_a = loeo(X, y, g, nombre, k, regla, n_arboles, a.semilla, X_aug, y_aug, g_aug)
        for cond, p, u in (("sin_aug", p_s, u_s), ("aug_bien", p_a, u_a)):
            fila = dict(modelo=nombre, k=k, condicion=cond, nivel="ecografia", n=len(y))
            fila.update({m: round(v, 3) for m, v in metricas(y, p, u).items()})
            fila.update(intervalos(y, p, u, n_boot, rng))
            filas.append(fila)
        # diferencia de AUC aumentado - sin aumentar, con IC por bootstrap pareado: si incluye 0,
        # no hay evidencia de que el augmentation cambie algo
        dif.append(dict(modelo=nombre, k=k,
                        **diferencia_pareada(y, p_a, u_a, p_s, u_s, n_boot, rng)))

        # 2) por fila: sin y con variantes agregadas ANTES de separar. Si el AUC sube con las
        #    variantes, la mejora es fuga y no capacidad de generalizar. (No lleva IC ni por
        #    ecografía: las filas no son independientes, es solo para mostrar el efecto.)
        Xc, yc = np.r_[X, X_aug], np.r_[y, y_aug]
        for cond, XX, yy in (("imagen_sin_aug", X, y), ("imagen_con_aug", Xc, yc)):
            p, u = cv_por_fila(XX, yy, nombre, k, regla, n_arboles, a.semilla)
            fila = dict(modelo=nombre, k=k, condicion=cond, nivel="fila", n=len(yy))
            fila.update({m: round(v, 3) for m, v in metricas(yy, p, u).items()})
            filas.append(fila)
        print("  listo", flush=True)

    os.makedirs(a.salida, exist_ok=True)
    res, dif = pd.DataFrame(filas), pd.DataFrame(dif)
    res.to_csv(os.path.join(a.salida, "augmentation_k_resultados.csv"), index=False)
    dif.to_csv(os.path.join(a.salida, "augmentation_k_diferencias.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nResultados:\n" + res[["modelo", "k", "condicion", "n", "auc", "auc_ic", "sens",
                                   "espec"]].to_string(index=False))
    print("\nDiferencia pareada aug_bien - sin_aug (si el IC incluye 0, no hay evidencia):\n"
          + dif[["modelo", "auc", "auc_ic", "auc_incluye_0"]].to_string(index=False))


if __name__ == "__main__":
    main()
