"""Filtros anti-speckle adicionales, registrados en pre.FILTROS."""
import cv2
import numpy as np
from skimage import restoration

try:
    import pywt
except ImportError:      # wavelet es opcional: pip install PyWavelets
    pywt = None


def _u8(x):
    # recorta a [0, 255] y convierte a uint8
    return np.clip(x, 0, 255).astype(np.uint8)


def _lee_kuan(im, w, kuan):
    """ Filtros adapatativos de Lee y Kuan.
    Queda la media local en zonas homgéneas (suaviza el speckle).
    Queda el pixel original cerca de bordes."""
    f = im.astype(np.float32)
    m = cv2.blur(f, (w, w)); m2 = cv2.blur(f * f, (w, w))   # media local
    v = np.maximum(m2 - m * m, 0)   # varianza local
    cu2 = np.median(v / np.maximum(m * m, 1e-6)) + 1e-6   # coeficiente de variación del speckle
    if kuan:
        ci2 = v / np.maximum(m * m, 1e-6)
        k = np.clip((1 - cu2 / np.maximum(ci2, 1e-6)) / (1 + cu2), 0, 1)
    else:
        k = np.clip(1 - cu2 * m * m / np.maximum(v, 1e-6), 0, 1)
    return _u8(m + k * (f - m))


def lee(im, w=5): return _lee_kuan(im, w, False)
def kuan(im, w=5): return _lee_kuan(im, w, True)
# filtro bilateral
def bilateral(im): return cv2.bilateralFilter(im, 5, 25, 3)
# filtro medias no locales
def nlm(im): return _u8(255 * restoration.denoise_nl_means(im / 255., patch_size=5, patch_distance=6, h=0.06, fast_mode=True))
# filtro variacion total
def tv(im): return _u8(255 * restoration.denoise_tv_chambolle(im / 255., weight=0.1))
# filtro guiado
def guiado(im, r=4, eps=400): return cv2.ximgproc.guidedFilter(im, im, r, eps)


def perona(im, n=15, kappa=15., lam=0.2):
    # Difusión anisotrópica de Perona-Malik
    u = im.astype(np.float32)
    for _ in range(n):
        d = [np.roll(u, s, a) - u for a in (0, 1) for s in (1, -1)]
        u = u + lam * sum(x * np.exp(-(x / kappa) ** 2) for x in d)
    return _u8(u)


def srad(im, n=20, dt=0.15):
    # Difusión anisotrópica para speckle, SRAD
    u = im.astype(np.float32) + 1
    for _ in range(n):
        gy, gx = np.gradient(u)
        lap = cv2.Laplacian(u, cv2.CV_32F)
        q2 = (0.5 * (gx**2 + gy**2) / u**2 - (lap / u) ** 2 / 16) / (1 + 0.25 * lap / u) ** 2
        q0 = np.median(np.maximum(q2, 0)) + 1e-6   # supuesto: q0^2 de la mediana
        c = np.clip(1 / (1 + (q2 - q0) / (q0 * (1 + q0))), 0, 1)
        div = np.gradient(c * gy, axis=0) + np.gradient(c * gx, axis=1)
        u = u + dt * div
    return _u8(u - 1)


def wavelet(im, wav="db4", niv=2):
    """Umbral BayesShrink de coeficientes wavelet en el dominio log (speckle multiplicativo)."""
    if pywt is None:
        raise ImportError("wavelet necesita: pip install PyWavelets")
    x = np.log1p(im.astype(np.float32))
    sigma = restoration.estimate_sigma(x)
    sal = restoration.denoise_wavelet(x, wavelet=wav, wavelet_levels=niv, method="BayesShrink",
                                      mode="soft", sigma=sigma, rescale_sigma=True)
    return _u8(np.expm1(sal))


def asf(im, radios=(3, 5, 7)):
    # Filtro alternado secuencial --> apertura y cierre con elipses crecientes.
    u = im
    for r in radios:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
        u = cv2.morphologyEx(cv2.morphologyEx(u, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    return u


def clahe(im):
    # Ecualización adaptativa del histograma
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)


def registrar(filtros, contrastes=None):
    """Agrega los filtros y CLAHE a los diccionarios de procesamiento.py."""
    filtros.update(lee5=lee, kuan5=kuan, bilateral=bilateral, nlm=nlm, tv=tv,
                   perona=perona, srad=srad, guiado=guiado, asf=asf)
    if pywt is not None:
        filtros["wavelet"] = wavelet
    # mediana 5x5 y después Wiener 3x3
    filtros["mediana_wiener"] = lambda im: filtros["wiener3"](cv2.medianBlur(im, 5))
    # Wiener sobre log: el speckle multiplicativo pasa a ser aditivo
    filtros["logwiener"] = lambda im: _u8(np.expm1(
        filtros["wiener3"](_u8(255 * np.log1p(im.astype(np.float32)) / np.log(256))).astype(np.float32)
        / 255 * np.log(256)))
    if contrastes is not None:
        contrastes["clahe"] = clahe
