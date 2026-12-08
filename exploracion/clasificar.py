"""Clasificación de ecografías (SOP vs. sana) a partir de las características.

Entrena SOLO con Dataverse y valida:
  - interna: leave-one-out por ecografía dentro de Dataverse (50 ecografías);
  - externa: modelo entrenado con todo Dataverse, probado en Kaggle sin
    reentrenar. Kaggle tiene 8 ecografías con muchas variantes cada una: se
    resume por ecografía (mediana de las probabilidades de sus imágenes).
    También se reporta la evaluación por imagen, que es incorrecta (trata las
    variantes como pacientes distintas), para mostrar cuánto engaña.

Desbalance (13 SOP vs. 37 sanas): los modelos "balanceados" usan
class_weight y/o un umbral igual a la proporción de SOP del entrenamiento
(≈ 0,26) en lugar de 0,5. El umbral sale solo del entrenamiento: no hay fuga.

Entradas: reports/caracteristicas_grupos.csv (una fila por ecografía) y
reports/caracteristicas_imagenes.csv (una fila por imagen), generados por
procesamiento/texturas.py.

Salidas (en reports/):
  clasificacion_resultados.csv     métricas con IC 95 % por bootstrap
  clasificacion_predicciones.csv   probabilidad de cada ecografía/imagen

Uso, desde la raíz del repo:
  python exploracion/clasificar.py
  python exploracion/clasificar.py --rapido  # prueba rápida (menos árboles y bootstrap)
  python exploracion/clasificar.py --extendido  # suma wavelet, PCA y control de adquisición

Con --extendido (requiere tablas generadas con `texturas.py --wavelet`) se agregan:
  - los mismos modelos con y sin las 20 características wavelet;
  - los mismos modelos con PCA(5) dentro del pipeline (se ajusta con el entrenamiento de
    cada vuelta del leave-one-out, nunca con la ecografía de prueba);
  - un control de adquisición: regresión logística solo con area_roi_px;
  - clasificacion_diferencias.csv: diferencia PAREADA (mismo remuestreo bootstrap) entre cada
    versión y su referencia, con IC 95 %. Si el IC incluye 0, no hay evidencia de efecto.
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Características
# Se excluyen las áreas en píxeles absolutos: dependen del tamaño de la imagen
# (adquisición), no de la paciente. En Kaggle separan las clases por sí solas.
EXCLUIR = {"area_roi_px", "area_total_px", "area_media_px",
           "area_mediana_px", "area_max_px", "area_min_px"}
# Versión reducida: las tres del conteo folicular (criterio clínico).
TRES = ["densidad_x1e4px", "n_foliculos", "frac_area_foliculos"]


# función que recorre la tabla de ecografías y devuelve la lista de características a usar (sin las excluidas)
def caracteristicas(grupos):
    return [c[:-4] for c in grupos.columns
            if c.endswith("_med") and c[:-4] not in EXCLUIR]


# función que arma un modelo nuevo sin entrenar según el nombre que se le pase
# cada modelo es un pipeline que primero rellena los valores faltantes y luego aplica el clasificador correspondiente
def crear_modelo(nombre, n_arboles, semilla):
    imp = SimpleImputer(strategy="median") # reemplaza los valores faltante con la mediana
    if nombre == "random_forest":
        return make_pipeline(imp, RandomForestClassifier(
            n_estimators=n_arboles, random_state=semilla))
    if nombre == "random_forest_bal":
        return make_pipeline(imp, RandomForestClassifier(
            n_estimators=n_arboles, class_weight="balanced_subsample",
            min_samples_leaf=3, random_state=semilla))
    if nombre == "random_forest_bal_pca":   # PCA(5) dentro del pipeline (sin fuga)
        return make_pipeline(imp, StandardScaler(), PCA(n_components=5, random_state=semilla),
                             RandomForestClassifier(
            n_estimators=n_arboles, class_weight="balanced_subsample",
            min_samples_leaf=3, random_state=semilla))
    if nombre == "mlp_pca":
        return make_pipeline(imp, StandardScaler(), PCA(n_components=5, random_state=semilla),
                             MLPClassifier(
            hidden_layer_sizes=(16,), alpha=1e-2, max_iter=3000, random_state=semilla))
    if nombre == "mlp":
        return make_pipeline(imp, StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(16,), alpha=1e-2, max_iter=3000,
            random_state=semilla))
    if nombre == "regresion_logistica_bal":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(
            C=0.5, class_weight="balanced", max_iter=5000))
    raise ValueError(nombre)
# random_state = semilla hace que el azar sea siempre el mismo, para que los resultados se repitan

# Configuraciones: (modelo, características, regla de umbral, rol)
# umbral "0.5": el de defecto
# "prevalencia": proporción de SOP del entrenamiento
CONFIGS = [
    ("random_forest",           "30", "0.5",         "sin corregir (referencia)"),
    ("mlp",                     "30", "0.5",         "sin corregir (referencia)"),
    ("random_forest_bal",       "30", "prevalencia", "modelo 1"),
    ("mlp",                     "30", "prevalencia", "modelo 2"),
    ("regresion_logistica_bal", "3",  "0.5",         "referencia simple"),
]
# Con --extendido. Conjuntos: "30" características base, "30+wav" suma las 20 wavelet,
# "3" las clínicas, "3+wav" las clínicas + wavelet, "area" solo area_roi_px (control).
CONFIGS_EXT = [
    ("random_forest_bal",       "30+wav", "prevalencia", "modelo 1 + wavelet"),
    ("mlp",                     "30+wav", "prevalencia", "modelo 2 + wavelet"),
    ("random_forest_bal_pca",   "30",     "prevalencia", "modelo 1 + PCA(5)"),
    ("mlp_pca",                 "30",     "prevalencia", "modelo 2 + PCA(5)"),
    ("regresion_logistica_bal", "3+wav",  "0.5",         "referencia simple + wavelet"),
    ("regresion_logistica_bal", "area",   "0.5",         "control de adquisición (solo area_roi_px)"),
]
# (versión, referencia): se compara cada versión nueva con la que no la tiene
PARES = [
    ("random_forest_bal|30+wav|prevalencia", "random_forest_bal|30|prevalencia", "wavelet"),
    ("mlp|30+wav|prevalencia",               "mlp|30|prevalencia",               "wavelet"),
    ("random_forest_bal_pca|30|prevalencia", "random_forest_bal|30|prevalencia", "PCA(5)"),
    ("mlp_pca|30|prevalencia",               "mlp|30|prevalencia",               "PCA(5)"),
    ("regresion_logistica_bal|3+wav|0.5",    "regresion_logistica_bal|3|0.5",    "wavelet"),
]


# Métricas
def metricas(y, p, umbral): # recibe las etiquetas reales, las probabilidades y el umbral
    yh = (p >= umbral).astype(int) # convierte cada probabilidad en "SOP" o "sana" según si supera el umbral
    # calcula la exactitud, el AUC, la sensibilidad y la especificidad
    return {"acc": (yh == y).mean(), # accuracy: proporción de predicciones correctas
            "auc": roc_auc_score(y, p), 
            "sens": yh[y == 1].mean(), # sensibilidad: proporción de SOP correctamente identificadas
            "espec": 1 - yh[y == 0].mean()} # especificidad: proporción de sanas correctamente identificadas


# función que calcula el intervalo de confianza del 95 % de cada métrica
def intervalos(y, p, umbral, n_boot, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    res = []
    for _ in range(n_boot): # repite n_boot veces el remuestreo con reemplazo
        s = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        res.append(metricas(y[s], p[s], umbral[s]))
    res = pd.DataFrame(res)
    return {k + "_ic": "[{:.2f}, {:.2f}]".format(*res[k].quantile([.025, .975])) # toma los percentiles 2,5 y 97,5 de todos esos valores
            for k in res}


# diferencia pareada entre dos versiones: el MISMO remuestreo de ecografías para ambas
def diferencia_pareada(y, p_a, u_a, p_b, u_b, n_boot, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        s = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        a, b = metricas(y[s], p_a[s], u_a[s]), metricas(y[s], p_b[s], u_b[s])
        d.append({k: a[k] - b[k] for k in a})
    d = pd.DataFrame(d)
    punto_a, punto_b = metricas(y, p_a, u_a), metricas(y, p_b, u_b)
    out = {}
    for k in ("auc", "acc", "sens", "espec"):
        lo, hi = d[k].quantile([.025, .975])
        out[k] = round(punto_a[k] - punto_b[k], 3)
        out[k + "_ic"] = "[{:.2f}, {:.2f}]".format(lo, hi)
        out[k + "_incluye_0"] = bool(lo <= 0 <= hi)
    return out


# función que devuelve la lista de características a usar según el nombre del conjunto
# Nombres de las características de cada conjunto (ver CONFIGS_EXT).
def conjunto(nombre, todas, wav):
    base = {"30": todas, "3": TRES, "area": ["area_roi_px"]}
    sumar_wav = nombre.endswith("+wav")
    return base[nombre.replace("+wav", "")] + (wav if sumar_wav else [])


# main
# lee de dónde leer los CSV, dónde guardar, la semilla y si es --rapido
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="reports/caracteristicas_grupos.csv")
    ap.add_argument("--imagenes", default="reports/caracteristicas_imagenes.csv")
    ap.add_argument("--salida", default="reports")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--extendido", action="store_true",
                    help="suma wavelet, PCA y control de adquisición (ver docstring)")
    ap.add_argument("--rapido", action="store_true",
                    help="100 árboles y 200 remuestreos, para probar")
    a = ap.parse_args()
    n_arboles, n_boot = (100, 200) if a.rapido else (300, 2000)
    rng = np.random.default_rng(a.semilla)

# carga los datos de los CSV, calcula las características a usar y separa Dataverse y Kaggle
    grupos = pd.read_csv(a.grupos)
    imagenes = pd.read_csv(a.imagenes)
    todas = [c for c in caracteristicas(grupos) if not c.startswith("wav_")]
    wav = [c[:-4] for c in grupos.columns if c.startswith("wav_") and c.endswith("_med")]
    if a.extendido and not wav:
        raise SystemExit("Faltan columnas wav_*: generar las tablas con texturas.py --wavelet")
    dv = grupos[grupos.fuente == "dv"].reset_index(drop=True)
    kg = imagenes[imagenes.fuente == "kaggle"].reset_index(drop=True)
    y_dv = dv.label.values
    print(f"Dataverse: {len(dv)} ecografías ({y_dv.sum()} SOP) | "
          f"Kaggle: {kg.grupo.nunique()} ecografías, {len(kg)} imágenes | "
          f"{len(todas)} características")

    filas, preds, guardado = [], [], {}
    for nombre, nfeat, regla, rol in CONFIGS + (CONFIGS_EXT if a.extendido else []):
        feats = conjunto(nfeat, todas, wav)
        X = dv[[f + "_med" for f in feats]].values
        print(f"  {nombre} ({nfeat} car., umbral {regla})...", flush=True)

        # Validación interna: una ecografía afuera por vez (50 total)
        # en cada vuelta entrena con 49, predice la que quedó afuera y guarda la probabilidad y el umbral.
        p_int = np.zeros(len(y_dv))
        u_int = np.zeros(len(y_dv))
        for i in range(len(y_dv)):
            tr = np.arange(len(y_dv)) != i
            m = crear_modelo(nombre, n_arboles, a.semilla).fit(X[tr], y_dv[tr])
            p_int[i] = m.predict_proba(X[i:i + 1])[0, 1]
            u_int[i] = 0.5 if regla == "0.5" else y_dv[tr].mean()

        # Validación externa: entrenar con todo Dataverse y probar en Kaggle
        # entrena con las 50 de Dataverse, predice las 320 imágenes de Kaggle y las agrupa por ecografía con la mediana
        m = crear_modelo(nombre, n_arboles, a.semilla).fit(X, y_dv)
        u_ext = 0.5 if regla == "0.5" else y_dv.mean()
        p_img = m.predict_proba(kg[feats].values)[:, 1]
        eco = (kg[["grupo", "label"]].assign(p=p_img)
               .groupby("grupo").agg(y=("label", "first"), p=("p", "median")))

        guardado[f"{nombre}|{nfeat}|{regla}"] = dict(
            y=y_dv, p=p_int, u=u_int, y_k=eco.y.values, p_k=eco.p.values,
            u_k=np.full(len(eco), u_ext))
        casos = [
            ("interna_Dataverse", "ecografia", y_dv, p_int, u_int),
            ("externa_Kaggle", "ecografia", eco.y.values, eco.p.values,
             np.full(len(eco), u_ext)),
            ("externa_Kaggle", "imagen_(incorrecto)", kg.label.values, p_img,
             np.full(len(kg), u_ext)),
        ]
        for val, nivel, y, p, u in casos:
            fila = {"modelo": nombre, "conjunto": nfeat, "n_caracteristicas": len(feats),
                    "umbral": regla, "rol": rol, "validacion": val,
                    "nivel": nivel, "n": len(y), "n_sop": int(y.sum())}
            fila.update({k: round(v, 3) for k, v in metricas(y, p, u).items()}) # calcula las métricas y las redondea a 3 decimales
            fila.update(intervalos(y, p, u, n_boot, rng)) # calcula los intervalos de confianza y los agrega al diccionario
            filas.append(fila)

        config = f"{nombre}|{nfeat}|{regla}"
        preds += [{"config": config, "validacion": "interna_Dataverse",
                   "grupo": g, "y": int(t), "p": round(pp, 4), "umbral": round(uu, 3)}
                  for g, t, pp, uu in zip(dv.grupo, y_dv, p_int, u_int)]
        preds += [{"config": config, "validacion": "externa_Kaggle",
                   "grupo": g, "y": int(r.y), "p": round(r.p, 4), "umbral": round(u_ext, 3)}
                  for g, r in eco.iterrows()]

    res = pd.DataFrame(filas)[["modelo", "conjunto", "n_caracteristicas", "umbral", "rol",
                               "validacion", "nivel", "n", "n_sop",
                               "acc", "acc_ic", "auc", "auc_ic",
                               "sens", "sens_ic", "espec", "espec_ic"]]
    os.makedirs(a.salida, exist_ok=True)
    res.to_csv(os.path.join(a.salida, "clasificacion_resultados.csv"), index=False)
    pd.DataFrame(preds).to_csv(os.path.join(a.salida, "clasificacion_predicciones.csv"),
                               index=False)

    if a.extendido:
        dif = []
        for nueva, ref, que in PARES:
            if nueva not in guardado or ref not in guardado:
                continue
            N, R = guardado[nueva], guardado[ref]
            for val, (y, pn, un, pr, ur) in (
                    ("interna_Dataverse", (N["y"], N["p"], N["u"], R["p"], R["u"])),
                    ("externa_Kaggle", (N["y_k"], N["p_k"], N["u_k"], R["p_k"], R["u_k"]))):
                if val == "externa_Kaggle":   # con 8 ecografías el bootstrap no es informativo
                    continue
                fila = dict(efecto=que, version=nueva, referencia=ref, validacion=val)
                fila.update(diferencia_pareada(y, pn, un, pr, ur, n_boot, rng))
                dif.append(fila)
        pd.DataFrame(dif).to_csv(os.path.join(a.salida, "clasificacion_diferencias.csv"), index=False)
        print("\nDiferencia pareada (versión - referencia), validación interna en Dataverse:")
        print(pd.DataFrame(dif)[["efecto", "version", "auc", "auc_ic", "acc", "acc_ic",
                                 "sens", "sens_ic"]].to_string(index=False))
    pd.set_option("display.width", 200)
    print("\nResultados por ecografía (la evaluación correcta):")
    print(res[res.nivel == "ecografia"][["modelo", "conjunto", "n_caracteristicas", "umbral",
                                         "validacion", "auc", "auc_ic", "sens",
                                         "espec"]].to_string(index=False))
    print(f"\nGuardado en {a.salida}/clasificacion_resultados.csv "
          f"y clasificacion_predicciones.csv")


if __name__ == "__main__":
    main()