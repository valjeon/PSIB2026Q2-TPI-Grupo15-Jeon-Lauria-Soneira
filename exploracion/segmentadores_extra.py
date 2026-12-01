"""Segmentadores extra para la exploración. Solo cambia el PASO DE CANDIDATOS (qué píxeles son
"posible folículo"); el resto del pipeline de segmentacion.py (morfología, re-umbral, watershed
para separar, filtros por área, circularidad, solidez y contraste con el anillo) es el mismo.
Así la comparación con multiotsu es justa: lo único que varía es cómo se buscan los candidatos.

Métodos (se piden con --metodos):
  tophat      top-hat negro (morfología) + Otsu sobre su respuesta: resalta lo oscuro y chico
  sauvola     umbral local de Sauvola (media y desvío en ventana de 51 px)
  niblack     umbral local de Niblack
  blob_log    blobs oscuros por Laplaciano de Gaussiana (espacio-escala); cada blob = un disco
  blob_dog    ídem con diferencia de gaussianas (aproxima al LoG, más rápida)
  blob_doh    ídem con determinante del Hessiano
  blob_*_u    los blobs dan DÓNDE hay un folículo (disco agrandado x1,5) y multi-Otsu da la FORMA
              (candidatos = disco agrandado AND píxeles oscuros). Es el uso de blobs como detector
              y del umbral como delineador.
  li, triangle, isodata   umbrales globales alternativos a Otsu (entropía cruzada mínima, geométrico
              por histograma y punto fijo iterativo)
  kmeans      k-means (k=3) sobre las intensidades del abanico; folículo = grupo más oscuro
  gmm         mezcla de 3 gaussianas ajustada con EM; folículo = componente más oscura
              (es la versión probabilística de multi-Otsu)
  mser        regiones extremas máximamente estables (OpenCV): manchas cuyo contorno es estable
              al variar el umbral. Se queda con las oscuras
  randwalk    random walker con semillas oscuras (15 % más oscuro) y claras (40 % más claro)
  slic        superpíxeles SLIC; folículo = superpíxeles de media más oscura que el umbral de Otsu
  cuenca      watershed por gradiente con semillas en los mínimos oscuros (h-minima)

SAM no está acá: necesita pesos que no se pueden bajar en este entorno (ver el README).
"""
import cv2
import numpy as np
from skimage import feature, filters, measure, morphology, segmentation

NUEVOS = ("tophat", "sauvola", "niblack", "blob_log", "blob_dog", "blob_doh", "cuenca",
          "blob_log_u", "blob_dog_u", "blob_doh_u",
          "li", "triangle", "isodata", "kmeans", "gmm", "mser", "randwalk", "slic")

# Parámetros fijos y visibles. Los umbrales de los blobs se eligieron con un barrido chico
# (4-5 valores por detector) mirando SOLO el conjunto de AJUSTE (con las variantes *_u); no se tocan después.
BLOB = dict(min_sigma=3, max_sigma=10, num_sigma=8, thr_log=0.08, thr_dog=0.05, thr_doh=0.001,
            overlap=0.5)
TOPHAT_TAM = 31      # px de 256: cubre folículos de hasta ~25 px de diámetro
LOCAL_VENTANA = 51
H_MINIMA = 10        # profundidad mínima (niveles de gris) para aceptar una semilla


def _discos(shape, blobs, roi, factor=np.sqrt(2)):
    m = np.zeros(shape, np.uint8)
    for y, x, s in blobs:
        cv2.circle(m, (int(round(x)), int(round(y))), max(int(round(s * factor)), 1), 1, -1)
    return m.astype(bool) & roi


def _blobs(pre, roi, tipo):
    # los folículos son oscuros: se detectan blobs claros sobre la imagen invertida, solo en el
    # abanico (afuera se rellena con la media para que el borde del abanico no genere blobs)
    inv = 255 - pre.astype(np.float32)
    inv[~roi] = inv[roi].mean() if roi.any() else 0
    inv /= 255.0
    kw = dict(min_sigma=BLOB["min_sigma"], max_sigma=BLOB["max_sigma"], overlap=BLOB["overlap"])
    if tipo == "log":
        b = feature.blob_log(inv, num_sigma=BLOB["num_sigma"], threshold=BLOB["thr_log"], **kw)
    elif tipo == "dog":
        b = feature.blob_dog(inv, threshold=BLOB["thr_dog"], **kw)
    else:
        b = feature.blob_doh(inv, num_sigma=BLOB["num_sigma"], threshold=BLOB["thr_doh"], **kw)
    return b


def candidatos(pre, roi, metodo):
    vals = pre[roi]
    if metodo == "tophat":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_TAM, TOPHAT_TAM))
        bth = cv2.morphologyEx(pre, cv2.MORPH_BLACKHAT, k)
        if bth[roi].max() == bth[roi].min():
            return np.zeros_like(roi)
        return (bth > filters.threshold_otsu(bth[roi])) & roi
    if metodo == "sauvola":
        return (pre < filters.threshold_sauvola(pre, window_size=LOCAL_VENTANA, k=0.2)) & roi
    if metodo == "niblack":
        return (pre < filters.threshold_niblack(pre, window_size=LOCAL_VENTANA, k=-0.2)) & roi
    if metodo.endswith("_u") and metodo.startswith("blob_"):
        b = _blobs(pre, roi, metodo.split("_")[1])
        try:
            t = filters.threshold_multiotsu(vals, classes=3)[0]
        except ValueError:
            t = filters.threshold_otsu(vals)
        zona = _discos(pre.shape, b, roi, factor=1.5 * (np.sqrt(2) if metodo != "blob_doh_u" else 1.0))
        return zona & (pre < t) & roi
    if metodo in ("blob_log", "blob_dog", "blob_doh"):
        b = _blobs(pre, roi, metodo.split("_")[1])
        return _discos(pre.shape, b, roi, factor=np.sqrt(2) if metodo != "blob_doh" else 1.0)
    if metodo in ("li", "triangle", "isodata"):
        f = {"li": filters.threshold_li, "triangle": filters.threshold_triangle,
             "isodata": filters.threshold_isodata}[metodo]
        return (pre < f(vals)) & roi
    if metodo == "kmeans":
        cv2.setRNGSeed(0)
        datos = vals.astype(np.float32).reshape(-1, 1)
        _, lab, cen = cv2.kmeans(datos, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                 3, cv2.KMEANS_PP_CENTERS)
        out = np.zeros_like(roi)
        out[roi] = lab.ravel() == int(np.argmin(cen.ravel()))
        return out
    if metodo == "gmm":
        # EM en 1D con 3 gaussianas, hecho a mano en numpy (sin depender de cv2.ml ni de sklearn).
        # Inicio determinístico: medias en los percentiles 15, 50 y 85.
        x = vals.astype(np.float64)
        mu = np.percentile(x, [15, 50, 85])
        var = np.full(3, x.var() / 3 + 1e-3)
        w = np.full(3, 1 / 3)
        for _ in range(60):
            pdf = w * np.exp(-0.5 * (x[:, None] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)
            post = pdf / np.maximum(pdf.sum(1, keepdims=True), 1e-300)
            nk = post.sum(0) + 1e-9
            mu_n = (post * x[:, None]).sum(0) / nk
            var = np.maximum((post * (x[:, None] - mu_n) ** 2).sum(0) / nk, 1.0)
            w = nk / nk.sum()
            if np.abs(mu_n - mu).max() < 1e-3:
                mu = mu_n
                break
            mu = mu_n
        pdf = w * np.exp(-0.5 * (x[:, None] - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)
        post = pdf / np.maximum(pdf.sum(1, keepdims=True), 1e-300)
        out = np.zeros_like(roi)
        out[roi] = post[:, int(np.argmin(mu))] > 0.5
        return out
    if metodo == "mser":
        t = filters.threshold_otsu(vals)
        regs, _ = cv2.MSER_create(5, 30, int(0.05 * roi.sum())).detectRegions(pre)
        out = np.zeros(pre.shape, bool)
        for r in regs:
            xs, ys = r[:, 0], r[:, 1]
            if pre[ys, xs].mean() < t:
                out[ys, xs] = True
        return out & roi
    if metodo == "randwalk":
        lo, hi = np.percentile(vals, [15, 40])
        lab = np.zeros(pre.shape, np.int32)
        lab[~roi] = -1
        lab[roi & (pre <= lo)] = 1
        lab[roi & (pre >= hi)] = 2
        if not (lab == 1).any() or not (lab == 2).any():
            return np.zeros_like(roi)
        res = segmentation.random_walker(pre.astype(np.float32) / 255.0, lab, beta=130, mode="cg_j")
        return (res == 1) & roi
    if metodo == "slic":
        sp = segmentation.slic(pre.astype(np.float32) / 255.0, n_segments=300, compactness=0.1,
                               channel_axis=None, mask=roi, start_label=1)
        t = filters.threshold_otsu(vals)
        out = np.zeros(pre.shape, bool)
        for r in measure.regionprops(sp, intensity_image=pre):
            if r.mean_intensity < t:
                out[sp == r.label] = True
        return out & roi
    if metodo == "cuenca":
        g = cv2.GaussianBlur(pre, (0, 0), 3)
        try:
            t = filters.threshold_multiotsu(vals, classes=3)[0]
        except ValueError:
            t = filters.threshold_otsu(vals)
        semillas = morphology.h_minima(g, H_MINIMA).astype(bool) & (g < t) & roi
        if not semillas.any():
            return np.zeros_like(roi)
        marc = np.zeros(pre.shape, np.int32)
        n = measure.label(semillas)
        marc[n > 0] = n[n > 0] + 1
        marc[(g > filters.threshold_otsu(vals)) | ~roi] = 1          # fondo: claro o fuera del abanico
        grad = filters.sobel(cv2.GaussianBlur(pre, (0, 0), 1.5).astype(np.float32))
        lab = segmentation.watershed(grad, marc)
        return (lab > 1) & roi
    raise ValueError(f"método desconocido: {metodo}")


def registrar(seg):
    """Reemplaza seg._umbral_oscuro por una versión que entiende los métodos nuevos y delega
    el resto en la original (misma suavización previa con sigma)."""
    original = seg._umbral_oscuro

    def _umbral_oscuro(pre, roi, metodo, sigma=2.0):
        if metodo in NUEVOS:
            if sigma > 0:
                pre = cv2.GaussianBlur(pre, (0, 0), sigma)
            return candidatos(pre, roi, metodo)
        return original(pre, roi, metodo, sigma)

    seg._umbral_oscuro = _umbral_oscuro
