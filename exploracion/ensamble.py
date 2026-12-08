"""Votación por mayoría entre segmentadores de candidatos a folículo.

Reemplaza solo el umbral
Agrega isodata, kmeans y:
  voto3: multiotsu, isodata y kmeans (es folículo si lo marcan 2 de 3).
  voto5: multiotsu, isodata, kmeans + otsu y li (es folículo si lo marcan 3 de 5).
Los resultados se guardan en exploracion/reports/.

Uso (desde la raíz del repo):
  python exploracion/ensamble.py comparar --mascaras mascaras.csv --conjunto ajuste \
      --metodos multiotsu voto3 voto5 --filtros wiener3 --contrastes ninguno
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage import filters
from sklearn.cluster import KMeans


AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "procesamiento"))
import preprocesamiento as pre
import segmentacion as seg
sys.path.insert(0, str(AQUI))
from filtros_extra import registrar
registrar(pre.FILTROS, pre.CONTRASTES)

_orig = seg._umbral_oscuro  # umbral original de segmentacion.py

# segmentadores que vota cada ensamble
VOTANTES = {
    "voto3": ["multiotsu", "isodata", "kmeans"],
    "voto5": ["multiotsu", "isodata", "kmeans", "otsu", "li"],
}


# función que genera la máscara de candidatos a folículo de un solo segmentador, dentro del abanico ecográfico
# se agregan los segmentadores con el suavizado gaussiano previo
def _simple(pre, roi, metodo, sigma):
    if metodo in ("multiotsu", "otsu", "li"):
        return _orig(pre, roi, metodo, sigma)
    if sigma > 0:
        pre = cv2.GaussianBlur(pre, (0, 0), sigma)
    vals = pre[roi]     # píxeles del abanico ecográfico
    if metodo == "isodata":
        return (pre < filters.threshold_isodata(vals)) & roi
    if metodo == "kmeans":
        km = KMeans(3, n_init=3, random_state=0).fit(vals.reshape(-1, 1).astype(float))
        oscuro = int(np.argmin(km.cluster_centers_.ravel()))
        lab = np.zeros(pre.shape, int) - 1
        lab[roi] = km.labels_
        return lab == oscuro
    raise ValueError(metodo)


def _umbral(pre, roi, metodo, sigma=2.0):
    # reemplazo de seg._umbral_oscuro
    # en los ensambles, cada segmentador vota por píxel y se considera folículo si la mayoría de segmentadores lo marcan
    if metodo in VOTANTES:
        v = VOTANTES[metodo]
        votos = sum(_simple(pre, roi, m, sigma).astype(np.uint8) for m in v)
        return (votos >= len(v) // 2 + 1) & roi
    if metodo in ("isodata", "kmeans"):
        return _simple(pre, roi, metodo, sigma)
    return _orig(pre, roi, metodo, sigma)


seg._umbral_oscuro = _umbral    # cambia al nuevo umbral

if __name__ == "__main__":
    # resultados en exploracion/reports/
    seg.REPORTES = AQUI / "reports"
    seg.REPORTES.mkdir(exist_ok=True)
    # se corre un comando de segmentacion.py (por defecto: comparar), con los argumentos que se pasen a este script
    cmd = sys.argv[1] if len(sys.argv) > 1 else "comparar"
    seg.COMANDOS[cmd](sys.argv[2:])
