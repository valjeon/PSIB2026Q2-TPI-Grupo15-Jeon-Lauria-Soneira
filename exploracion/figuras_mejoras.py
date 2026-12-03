"""Figuras del pipeline paso a paso, sobre ecografías concretas (segunda etapa del trabajo).

Complementa a procesamiento/figuras.py (gráficos de resultados de la primera etapa) sin tocar
procesamiento/: reproduce la segmentación de segmentacion.py paso a paso con sus mismas funciones
y verifica, imagen por imagen, que el resultado coincide con segment_detalle.

Por cada ecografía escribe en exploracion/reports/proceso/<imagen>/:
  p1_preprocesamiento.png          original, marcas detectadas, inpainting, recorte, 256 × 256 y abanico (ROI)
  p2_filtro_speckle.png            sin filtrar, filtro elegido y otros (--filtros-comp), con un recorte ampliado
  p3_multiotsu.png                 histograma del abanico con los umbrales de multi-Otsu y las 3 clases
  p4_segmentacion_pasos.png        los 8 pasos: umbral, morfología, re-umbral, borde, distancia, watershed, criterios
  p5_criterios_candidatos.png      cada candidato: aceptado o el criterio por el que se rechazó, con conteos
  p6_regiones_caracteristicas.png  folículos numerados, estroma y anillos de interfaz (de dónde salen las características)
  p7_deteccion_vs_manual.png       contra la máscara manual: encontrados, falsos positivos y perdidos (IoU ≥ 0,5)
y además exploracion/reports/proceso/resumen_pipeline.png: una fila por ecografía, una columna por etapa.

Necesita data/clean/ (procesamiento/limpieza.py) y, para p7 y la elección automática, un CSV de máscaras.

Uso (desde la raíz del repo):
    python exploracion/figuras_mejoras.py --mascaras mascaras_dv_completa.csv   # Dataverse, imagen completa
    python exploracion/figuras_mejoras.py                                        # Kaggle (mascaras.csv)
    python exploracion/figuras_mejoras.py --mascaras mascaras_dv_completa.csv --img dv_pco_3 dv_normal_23
"""
from collections import Counter
from pathlib import Path
import argparse
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, segmentation
from skimage import filters as sk_filters

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "procesamiento"))
import segmentacion as seg  # noqa: E402
from figuras import (C_PCOS, C_SANA, INK, INK2, MUTED, NOMBRE_CLASE, ROOT, estilo,  # noqa: E402
                     fuente_de, guardar, leer_csv, nombre_fuente, titulo)


def _coma(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


VERDE, ROJO, AMARILLO, CELESTE = "#00a844", "#e53935", "#fdd835", "#00b0ff"
COLOR_MOTIVO = {
    "": ROJO, "área chica": "#9e9e9e", "área grande": "#8e24aa", "circularidad": "#fb8c00",
    "solidez": "#6d4c41", "elongación": "#d81b60", "contacto": AMARILLO, "contraste": CELESTE,
}
TEXTO_MOTIVO = {
    "": "Aceptado (folículo)", "área chica": "Rechazo: área chica", "área grande": "Rechazo: área grande",
    "circularidad": "Rechazo: circularidad", "solidez": "Rechazo: solidez",
    "elongación": "Rechazo: elongación", "contacto": "Rechazo: contacto con otras zonas oscuras",
    "contraste": "Rechazo: poco contraste con el entorno",
}


def _colores_etiquetas(lab, base, alpha=0.5, seed=3):
    """Cada región etiquetada con un color distinto, sobre la ecografía en gris."""
    rgb = np.dstack([base] * 3).astype(np.float32) / 255
    ids = np.unique(lab[lab > 0])
    if len(ids):
        pal = plt.get_cmap("tab20")(np.random.default_rng(seed).permutation(20))[:, :3]
        for k, i in enumerate(ids):
            m = lab == i
            rgb[m] = (1 - alpha) * rgb[m] + alpha * pal[k % 20]
    return rgb


def _contorno(ax, m, color, lw=1.6, ls="solid"):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def _relleno(ax, m, color, alpha=0.4):
    if m.any():
        ax.imshow(np.ma.masked_where(~m, m), cmap=matplotlib.colors.ListedColormap([color]),
                  alpha=alpha, interpolation="nearest")


def _panel(ax, img, tit, cmap="gray"):
    if img.ndim == 2:
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(img, interpolation="nearest")
    ax.set_title(tit, fontsize=11.5, fontweight="normal", loc="center")
    ax.axis("off")


def _n_reg(lab):
    n = len(np.unique(lab[lab > 0]))
    return f"{n} {'región' if n == 1 else 'regiones'}"


def segmentar_con_pasos(entrada, filtro="wiener3", contraste="ninguno", metodo="multiotsu", tam=256,
                        area_min=80, area_max_frac=0.08, circ_min=0.40, solidez_min=0.75,
                        elong_min=0.35, contraste_min=25, contacto_max=0.25, anillo=4,
                        sigma_umbral=2.0, min_dist=7):
    """Repite, paso a paso, lo que hace seg.segment_detalle (con sus mismos valores por defecto) y
    guarda cada resultado intermedio en `pasos`, más el motivo por el que se rechazó cada candidato.
    Usa las mismas funciones internas de segmentacion.py; al final se compara con segment_detalle
    para asegurar que las figuras muestran exactamente lo que hace el pipeline."""
    pasos = {}
    g = seg.base_aspecto(entrada, tam)
    roi = seg.mascara_abanico(g)
    pre = seg.preprocesar_roi(g, roi, filtro, contraste)

    m = seg._umbral_oscuro(pre, roi, metodo, sigma_umbral).astype(np.uint8)
    suave = cv2.GaussianBlur(pre, (0, 0), sigma_umbral) if sigma_umbral > 0 else pre
    umbrales = []
    if metodo == "multiotsu":
        try:
            umbrales = list(sk_filters.threshold_multiotsu(suave[roi], classes=3))
        except ValueError:
            umbrales = [sk_filters.threshold_otsu(suave[roi])]
    elif metodo == "otsu":
        umbrales = [sk_filters.threshold_otsu(suave[roi])]
    pasos.update(suave=suave, umbrales=umbrales, umbral_bin=m.astype(bool))

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = ndi.binary_fill_holes(m)
    lab = measure.label(m)
    pasos["morfologia"] = lab.copy()

    lab = seg._reumbralar(lab, pre, area_max_frac * roi.sum(), elong_min, area_min, k)
    pasos["reumbral"] = lab.copy()
    lab = segmentation.clear_border(lab, mask=roi)
    pasos["sin_borde"] = lab.copy()

    if lab.max() > 0:
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(lab > 0), 1)
        picos = feature.peak_local_max(dist, min_distance=min_dist, labels=lab, exclude_border=False)
        marc = np.zeros(lab.shape, np.int32)
        marc[tuple(picos.T)] = np.arange(1, len(picos) + 1)
        sin_pico = (lab > 0) & ~np.isin(lab, np.unique(lab[marc > 0]))
        lab = segmentation.watershed(-dist, marc, mask=(lab > 0) & ~sin_pico)
        pasos.update(distancia=dist, picos=picos)
        if sin_pico.any():
            extra = measure.label(sin_pico)
            lab[extra > 0] = extra[extra > 0] + lab.max()
    pasos["watershed"] = lab.copy()

    # criterios de forma, contacto y contraste (con el motivo de cada rechazo)
    area_max = area_max_frac * roi.sum()
    final = np.zeros(lab.shape, np.int32)
    rechazos = np.zeros(lab.shape, np.int32)
    ka = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * anillo + 1, 2 * anillo + 1))
    libre = roi & (lab == 0)
    oscuro_total = lab > 0
    prefl = pre.astype(np.float32)
    motivos, k_id = {}, 0
    for r in measure.regionprops(lab):
        if r.perimeter == 0:
            continue
        circ = 4 * np.pi * r.area / r.perimeter ** 2
        elong = r.axis_minor_length / max(r.axis_major_length, 1e-6)
        motivo = ("área chica" if r.area < area_min else "área grande" if r.area > area_max
                  else "circularidad" if circ < circ_min else "solidez" if r.solidity < solidez_min
                  else "elongación" if elong < elong_min else "")
        if not motivo:
            m_r = (lab == r.label).astype(np.uint8)
            anillo_r = cv2.dilate(m_r, ka).astype(bool) & (m_r == 0) & roi
            fuera = anillo_r & libre
            contacto = (anillo_r & oscuro_total).sum() / max(anillo_r.sum(), 1)
            if not (fuera.sum() > 0 and contacto <= contacto_max):
                motivo = "contacto"
            elif contraste_min > 0 and prefl[fuera].mean() - prefl[m_r > 0].mean() < contraste_min:
                motivo = "contraste"
        motivos[r.label] = motivo
        if not motivo:
            k_id += 1
            final[lab == r.label] = k_id
        else:
            rechazos[lab == r.label] = r.label
    pasos["motivos"] = motivos
    d = dict(base=g, pre=pre, roi=roi, labels=final, mask=final > 0, rechazos=rechazos > 0, n_foliculos=k_id)

    # control: tiene que dar lo mismo que el pipeline
    ref = seg.segment_detalle(entrada, filtro=filtro, contraste=contraste, metodo=metodo, tam=tam)
    if not (np.array_equal(ref["labels"], final) and np.array_equal(ref["rechazos"], d["rechazos"])):
        print("    AVISO: la reproducción paso a paso no coincide con segment_detalle; "
              "¿cambió segmentacion.py? Las figuras muestran la reproducción, no el pipeline.")
    return d, pasos


def _segmentar_con_pasos(ruta, args):
    return segmentar_con_pasos(ruta, filtro=args.seg_filtro, contraste=args.seg_contraste,
                               metodo=args.seg_metodo)


def p1_preprocesamiento(ruta, d, args, out):
    """Original → marcas detectadas → inpainting → recorte → 256 × 256 → abanico (ROI)."""
    from preprocesamiento import a_gris, leer, mascara_marcas, quitar_marcas, recortar_util
    from segmentacion import mascara_relleno
    rgb = leer(ruta)
    marcas = mascara_marcas(rgb) > 0
    sin_marcas = quitar_marcas(rgb)[0]
    recorte = recortar_util(sin_marcas)
    g = d["base"]
    relleno = mascara_relleno(g)
    fig, axs = plt.subplots(1, 6, figsize=(21, 4.2))
    _panel(axs[0], rgb, f"1. Original\n{rgb.shape[1]} × {rgb.shape[0]} px")
    _panel(axs[1], a_gris(rgb), f"2. Marcas detectadas\n({_coma(100 * marcas.mean(), 1)} % de la imagen)")
    _relleno(axs[1], marcas, ROJO, 0.7)
    _panel(axs[2], sin_marcas, "3. Gris + inpainting\nde las marcas")
    _panel(axs[3], recorte, f"4. Recorte del área útil\n{recorte.shape[1]} × {recorte.shape[0]} px")
    _panel(axs[4], g, "5. 256 × 256 px\n(aspecto conservado)")
    _panel(axs[5], g, "6. Abanico (ROI)" + ("\n+ relleno de aumentación" if relleno.any() else "\n(campo útil)"))
    _relleno(axs[5], d["roi"], CELESTE, 0.18)
    _contorno(axs[5], d["roi"], CELESTE, 2)
    _relleno(axs[5], relleno & ~d["roi"], AMARILLO, 0.5)
    fig.tight_layout()
    guardar(fig, out / "p1_preprocesamiento.png", args)


def p2_filtro(d, args, out, lado=64):
    """La imagen antes y después del filtro anti-speckle, con un recorte ampliado."""
    from preprocesamiento import filtrar
    g, roi = d["base"], d["roi"]
    otros = [f for f in args.filtros_comp if f != args.seg_filtro]
    imgs = [("Sin filtrar", g), (f"{args.seg_filtro} (elegido)", d["pre"])] + [(f, filtrar(g, f)) for f in otros]
    # recorte: el cuadrado de lado×lado dentro del ROI con más folículos segmentados
    dist = ndi_distance(roi)
    cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    if d["mask"].any():
        ys, xs = np.where(d["mask"])
        cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - lado // 2, 0, g.shape[0] - lado))
    x0 = int(np.clip(cx - lado // 2, 0, g.shape[1] - lado))
    fig, axs = plt.subplots(2, len(imgs), figsize=(3.6 * len(imgs), 7.4))
    for j, (t, im) in enumerate(imgs):
        _panel(axs[0, j], im, t)
        axs[0, j].add_patch(plt.Rectangle((x0, y0), lado, lado, fill=False, edgecolor=AMARILLO, linewidth=1.6))
        _panel(axs[1, j], im[y0:y0 + lado, x0:x0 + lado], f"Ampliación ({lado} × {lado} px)")
    fig.tight_layout()
    guardar(fig, out / "p2_filtro_speckle.png", args)


def ndi_distance(m):
    from scipy import ndimage as ndi
    return ndi.distance_transform_edt(m)


def p3_multiotsu(d, pasos, args, out):
    """Histograma del abanico suavizado con los umbrales de multi-Otsu y las 3 clases en la imagen."""
    suave, roi, t = pasos["suave"], d["roi"], pasos.get("umbrales", [])
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    v = suave[roi]
    a0.hist(v, bins=128, range=(0, 256), color=MUTED, edgecolor="none")
    lim = [0] + list(t) + [256]
    tonos = ["#1565c0", "#90a4ae", "#eceff1"]
    nombres = ["oscura (folículos)", "intermedia (estroma)", "brillante (tejido brillante)"]
    for i in range(len(lim) - 1):
        a0.axvspan(lim[i], lim[i + 1], color=tonos[min(i, 2)], alpha=0.22, zorder=0,
                   label=f"Clase {nombres[min(i, 2)]}" if len(t) == 2 else None)
    for k, ti in enumerate(t):
        a0.axvline(ti, color=INK, linewidth=2 if k == 0 else 1.2, linestyle="-" if k == 0 else "--")
        a0.text(ti + 2, a0.get_ylim()[1] * 0.92, f"t{k + 1} = {ti:.0f}", fontsize=11, color=INK)
    a0.set_xlabel("Nivel de gris dentro del abanico (filtrada y suavizada, σ = 2)")
    a0.set_ylabel("Píxeles")
    a0.set_xlim(0, 255)
    if len(t) == 2:
        a0.legend(loc="upper right", fontsize=10)
    titulo(a0, "Multi-Otsu (3 clases): se queda con la más oscura", args)
    clases = np.zeros(suave.shape, np.uint8)
    for ti in t:
        clases += (suave >= ti).astype(np.uint8)
    rgb = np.full(suave.shape + (3,), 0.12)
    for i in range(len(t) + 1):
        rgb[(clases == i) & roi] = matplotlib.colors.to_rgb(tonos[min(i, 2)])
    _panel(a1, rgb, "Clases dentro del abanico")
    _contorno(a1, roi, INK2, 1)
    _panel(a2, d["pre"], "Clase oscura (binaria)")
    _relleno(a2, pasos["umbral_bin"], "#1565c0", 0.55)
    fig.tight_layout()
    guardar(fig, out / "p3_multiotsu.png", args)


def p4_segmentacion(d, pasos, args, out):
    """Los 8 pasos de segment_detalle, de la imagen filtrada a los folículos aceptados."""
    g = d["base"]
    ws = pasos.get("watershed", pasos["sin_borde"])
    fig, axs = plt.subplots(2, 4, figsize=(17, 9.2))
    a = axs.ravel()
    _panel(a[0], pasos["suave"], f"1. Filtrada ({args.seg_filtro})\ny suavizada (σ = 2)")
    _contorno(a[0], d["roi"], CELESTE, 1.2)
    _panel(a[1], d["pre"], "2. Umbral multi-Otsu:\nclase oscura")
    _relleno(a[1], pasos["umbral_bin"], "#1565c0", 0.55)
    _panel(a[2], _colores_etiquetas(pasos["morfologia"], g),
           f"3. Apertura + cierre + relleno\n{_n_reg(pasos['morfologia'])}")
    _panel(a[3], _colores_etiquetas(pasos["reumbral"], g),
           f"4. Re-umbral (Otsu local) de\nregiones grandes o irregulares · {_n_reg(pasos['reumbral'])}")
    quitadas = (pasos["reumbral"] > 0) & (pasos["sin_borde"] == 0)
    _panel(a[4], _colores_etiquetas(pasos["sin_borde"], g),
           f"5. Sin las que tocan el borde\ndel abanico · {_n_reg(pasos['sin_borde'])}")
    _contorno(a[4], quitadas, INK2, 1.2, "dashed")
    if "distancia" in pasos:
        dist = pasos["distancia"]
        a[5].imshow(g, cmap="gray", vmin=0, vmax=255, alpha=0.6)
        a[5].imshow(np.ma.masked_where(dist <= 0, dist), cmap="magma", interpolation="nearest")
        pk = pasos["picos"]
        if len(pk):
            a[5].scatter(pk[:, 1], pk[:, 0], s=22, color=CELESTE, edgecolor=INK, linewidth=0.6, zorder=3)
        a[5].set_title(f"6. Transformada de distancia\n+ {len(pk)} picos (marcadores)", fontsize=11.5,
                       fontweight="normal", loc="center")
        a[5].axis("off")
    else:
        a[5].axis("off")
    _panel(a[6], _colores_etiquetas(ws, g), f"7. Watershed: separa\nfolículos pegados · {_n_reg(ws)}")
    _panel(a[7], g, f"8. Criterios de forma y contraste\n{d['n_foliculos']} aceptados · "
                    f"{sum(1 for m in pasos['motivos'].values() if m)} rechazados")
    _relleno(a[7], d["mask"], ROJO, 0.45)
    _contorno(a[7], d["mask"], ROJO, 1.6)
    _contorno(a[7], d["rechazos"], AMARILLO, 1.3)
    if not args.sin_titulo:
        fig.suptitle("Segmentación de folículos paso a paso", x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(h_pad=3.5)
    guardar(fig, out / "p4_segmentacion_pasos.png", args)


def p5_criterios(d, pasos, args, out):
    """Cada candidato (tras watershed) coloreado según si se aceptó o por qué se rechazó."""
    ws = pasos.get("watershed", pasos["sin_borde"])
    mot = pasos["motivos"]
    cuenta = Counter(mot.values())
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 0.85]})
    _panel(a0, d["base"], "")
    for lab_id, m in mot.items():
        reg = ws == lab_id
        _relleno(a0, reg, COLOR_MOTIVO[m], 0.5)
        _contorno(a0, reg, COLOR_MOTIVO[m], 1.4)
    _contorno(a0, d["roi"], INK2, 0.8, "dashed")
    titulo(a0, "Candidatos: aceptados y rechazados", args)
    a1.axis("off")
    filas = [k for k in COLOR_MOTIVO if cuenta.get(k)]
    for i, k in enumerate(filas):
        y = 0.95 - i * 0.085
        a1.add_patch(plt.Rectangle((0.0, y - 0.025), 0.05, 0.05, color=COLOR_MOTIVO[k], transform=a1.transAxes))
        a1.text(0.08, y, f"{TEXTO_MOTIVO[k]}: {cuenta[k]}", transform=a1.transAxes, va="center", fontsize=12.5,
                fontweight="bold" if k == "" else "normal")
    reglas = ("Se acepta si: 80 px ≤ área ≤ 8 % del abanico, circularidad ≥ 0,40,\n"
              "solidez ≥ 0,75, eje menor/mayor ≥ 0,35, ≤ 25 % del anillo de 4 px\n"
              "tocando otras zonas oscuras y entorno ≥ 25 niveles más brillante.")
    a1.text(0.0, 0.95 - len(filas) * 0.085 - 0.05, reglas, transform=a1.transAxes, va="top", fontsize=11, color=INK2)
    fig.tight_layout()
    guardar(fig, out / "p5_criterios_candidatos.png", args)


def p6_regiones(d, args, out, margen_estroma=3, ancho_anillo=4):
    """Las regiones de las que salen las características: folículos, estroma y anillos de interfaz."""
    import cv2
    from skimage import measure
    g, roi, mask, lab = d["base"], d["roi"], d["mask"], d["labels"]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margen_estroma + 1,) * 2)
    estroma = roi & ~cv2.dilate(mask.astype(np.uint8), k3).astype(bool)
    k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ancho_anillo + 1,) * 2)
    anillos = cv2.dilate(mask.astype(np.uint8), k4).astype(bool) & ~mask & roi  # = "fuera" de metricas_foliculos
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.6))
    _panel(axs[0], g, f"Folículos numerados ({d['n_foliculos']})")
    _contorno(axs[0], roi, CELESTE, 1.2)
    for r in measure.regionprops(lab):
        _contorno(axs[0], lab == r.label, ROJO, 1.5)
        axs[0].text(r.centroid[1], r.centroid[0], str(r.label), color=AMARILLO, fontsize=9, ha="center",
                    va="center", fontweight="bold")
    _panel(axs[1], g, f"Folículos y estroma\n(estroma = abanico − folículos dilatados {margen_estroma} px)")
    _relleno(axs[1], estroma, VERDE, 0.32)
    _relleno(axs[1], mask, ROJO, 0.5)
    _contorno(axs[1], d["rechazos"], AMARILLO, 1.1)
    _panel(axs[2], g, f"Interfaz: anillo de {ancho_anillo} px alrededor\nde cada folículo (contraste, CNR, gradiente)")
    _relleno(axs[2], anillos, CELESTE, 0.55)
    _contorno(axs[2], mask, ROJO, 1.3)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ROJO, label="Folículo"), Patch(color=VERDE, alpha=0.5, label="Estroma (GLCM, brillo, entropía)"),
                        Patch(color=CELESTE, label="Anillo de interfaz"), Patch(facecolor="none", edgecolor=AMARILLO, label="Zona oscura rechazada")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar(fig, out / "p6_regiones_caracteristicas.png", args)


def _emparejar(pred_lab, gt_lab, iou_min):
    """Qué etiquetas automáticas y manuales se emparejan con IoU ≥ iou_min (igual que deteccion_foliculos)."""
    ip, ig = np.unique(pred_lab[pred_lab > 0]), np.unique(gt_lab[gt_lab > 0])
    ok_p, ok_g = set(), set()
    for a in ip:
        ma = pred_lab == a
        for b in ig:
            mb = gt_lab == b
            inter = (ma & mb).sum()
            if inter and inter / (ma | mb).sum() >= iou_min:
                ok_p.add(a)
                ok_g.add(b)
    return ip, ig, ok_p, ok_g


def p7_deteccion(r, d, args, out):
    """Contra la máscara manual: folículos encontrados, falsos positivos y folículos perdidos."""
    from segmentacion import leer_mascara, metricas_mascara, recortar_a_zona
    gt = leer_mascara(r)
    if gt.shape != d["labels"].shape:
        return print(f"    p7: la máscara manual mide {gt.shape} y la imagen {d['labels'].shape}; se saltea")
    zona = np.ones(gt.shape, bool)
    zlado = int(r.get("zlado") or 0)
    if zlado > 0:
        zona[:] = False
        zx, zy = int(r["zx"]), int(r["zy"])
        zona[zy:zy + zlado, zx:zx + zlado] = True
    gt_lab, pred_lab = recortar_a_zona(gt, zona), recortar_a_zona(d["labels"], zona)
    ip, ig, ok_p, ok_g = _emparejar(pred_lab, gt_lab, args.iou)
    dice = metricas_mascara(pred_lab > 0, gt_lab > 0)["dice"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.8))
    _panel(axs[0], d["base"], f"Manual ({len(ig)} folículos)")
    _relleno(axs[0], gt_lab > 0, VERDE, 0.4)
    _contorno(axs[0], gt_lab > 0, VERDE, 1.6)
    _panel(axs[1], d["base"], f"Automática ({len(ip)} folículos)")
    _relleno(axs[1], pred_lab > 0, ROJO, 0.4)
    _contorno(axs[1], pred_lab > 0, ROJO, 1.6)
    _panel(axs[2], d["base"], f"Detección por folículo (IoU ≥ {_coma(args.iou, 1)})\n"
                              f"Dice {_coma(dice)} · encontrados {len(ok_g)}/{len(ig)} · "
                              f"aciertos {len(ok_p)}/{len(ip)}")
    for a in ip:
        c = "#2e7d32" if a in ok_p else ROJO
        _relleno(axs[2], pred_lab == a, c, 0.45)
        _contorno(axs[2], pred_lab == a, c, 1.5)
    for b in ig:
        if b not in ok_g:
            _contorno(axs[2], gt_lab == b, CELESTE, 2, "dashed")
    for ax in axs:
        if zlado > 0 and zlado < gt.shape[0]:
            ax.add_patch(plt.Rectangle((int(r["zx"]), int(r["zy"])), zlado, zlado, fill=False,
                                       edgecolor=AMARILLO, linewidth=1.4, linestyle="--"))
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color="#2e7d32", label="Automático que coincide con uno manual"),
                        Patch(color=ROJO, label="Automático sin par (falso positivo)"),
                        Line2D([], [], color=CELESTE, linestyle="--", linewidth=2, label="Manual no encontrado")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar(fig, out / "p7_deteccion_vs_manual.png", args)


def resumen_pipeline(casos, args, out):
    """Una fila por ecografía y una columna por etapa: la figura compacta para el informe."""
    from preprocesamiento import leer
    cols = ["Original", f"Preprocesada\n({args.seg_filtro})", "Umbral multi-Otsu", "Candidatos\n(tras watershed)",
            "Folículos aceptados\ny rechazados", "Folículos y estroma"]
    fig, axs = plt.subplots(len(casos), len(cols), figsize=(3.1 * len(cols), 3.25 * len(casos) + 0.5), squeeze=False)
    import cv2
    for i, (r, ruta, d, pasos) in enumerate(casos):
        g = d["base"]
        ws = pasos.get("watershed", pasos["sin_borde"])
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        estroma = d["roi"] & ~cv2.dilate(d["mask"].astype(np.uint8), k3).astype(bool)
        _panel(axs[i, 0], leer(ruta), "")
        _panel(axs[i, 1], d["pre"], "")
        _panel(axs[i, 2], d["pre"], "")
        _relleno(axs[i, 2], pasos["umbral_bin"], "#1565c0", 0.55)
        _panel(axs[i, 3], _colores_etiquetas(ws, g), "")
        _panel(axs[i, 4], g, "")
        _relleno(axs[i, 4], d["mask"], ROJO, 0.45)
        _contorno(axs[i, 4], d["mask"], ROJO, 1.4)
        _contorno(axs[i, 4], d["rechazos"], AMARILLO, 1.1)
        axs[i, 4].text(0.5, -0.03, f"{d['n_foliculos']} {'folículo' if d['n_foliculos'] == 1 else 'folículos'}", transform=axs[i, 4].transAxes,
                       ha="center", va="top", fontsize=11)
        _panel(axs[i, 5], g, "")
        _relleno(axs[i, 5], estroma, VERDE, 0.32)
        _relleno(axs[i, 5], d["mask"], ROJO, 0.5)
        cl = r["clase"] if r else ("infected" if "infected" in str(ruta) and "notinfected" not in str(ruta) else "notinfected")
        axs[i, 0].text(-0.05, 0.5, f"{NOMBRE_CLASE.get(cl, cl)}\n{nombre_fuente(fuente_de(Path(ruta).name))}",
                       transform=axs[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=12.5,
                       fontweight="bold", color=C_PCOS if cl == "infected" else C_SANA)
    for j, t in enumerate(cols):
        axs[0, j].set_title(t, fontsize=12, fontweight="normal", loc="center")
    fig.tight_layout(h_pad=1.6)
    guardar(fig, out / "resumen_pipeline.png", args)


def _ejemplos(n_por_clase, args, conjunto="reporte"):
    """Imágenes con máscara manual del conjunto de reporte: PCOS, la que tiene más folículos marcados;
    sana, la más típica (cerca de la mediana de folículos marcados)."""
    filas = leer_csv(ROOT / args.mascaras)
    if filas is None:
        return None
    out = []
    for cl in ("infected", "notinfected"):
        fs = [r for r in filas if r["clase"] == cl and r["conjunto"] == conjunto
              and (ROOT / r["imagen"]).exists() and int(r["n_foliculos"]) > 0]
        if not fs:
            continue
        if cl == "infected":
            fs.sort(key=lambda r: (-int(r["n_foliculos"]), r["imagen"]))
        else:
            med = np.median([int(r["n_foliculos"]) for r in fs])
            fs.sort(key=lambda r: (abs(int(r["n_foliculos"]) - med), r["imagen"]))
        out += fs[:n_por_clase]
    return out


def _casos_proceso(args):
    """Imágenes para --proceso: las de --img (parte del nombre) o, si no se pasa, una PCOS con más
    folículos marcados y una sana típica del conjunto de reporte de --mascaras."""
    filas = leer_csv(ROOT / args.mascaras) or []
    casos = []
    if args.img:
        for clave in args.img:
            r = next((x for x in filas if clave in x["imagen"] and (ROOT / x["imagen"]).exists()), None)
            if r is not None:
                casos.append((r, ROOT / r["imagen"]))
                continue
            cand = sorted(p for p in (ROOT / "data" / "clean").rglob("*") if clave in p.name)
            if cand:
                casos.append((None, cand[0]))
            else:
                print(f"  --img: no encontré '{clave}' en {args.mascaras} ni en data/clean/")
    else:
        casos = [(r, ROOT / r["imagen"]) for r in (_ejemplos(1, args) or [])]
    return casos


def figuras_proceso(args, out):
    casos = _casos_proceso(args)
    if not casos:
        return print(f"  no hay imágenes: generá data/clean/ (limpieza.py), revisá --mascaras ({args.mascaras}) o pasá --img")
    base_out = out
    resumen = []
    for r, ruta in casos:
        dest = base_out / ruta.stem
        dest.mkdir(parents=True, exist_ok=True)
        print(f" {ruta.relative_to(ROOT)}")
        d, pasos = _segmentar_con_pasos(ruta, args)
        resumen.append((r, ruta, d, pasos))
        for f, a in ((p1_preprocesamiento, (ruta, d)), (p2_filtro, (d,)), (p3_multiotsu, (d, pasos)),
                     (p4_segmentacion, (d, pasos)), (p5_criterios, (d, pasos)), (p6_regiones, (d,))):
            try:
                f(*a, args, dest)
            except Exception as e:
                print(f"    {f.__name__}: error ({type(e).__name__}: {e})")
        if r is not None:
            try:
                p7_deteccion(r, d, args, dest)
            except Exception as e:
                print(f"    p7_deteccion: error ({type(e).__name__}: {e})")
    resumen_pipeline(resumen, args, base_out)


def main():
    ap = argparse.ArgumentParser(description="Figuras del pipeline paso a paso sobre ecografías concretas")
    ap.add_argument("--mascaras", default="mascaras.csv",
                    help="CSV de máscaras manuales (p. ej. mascaras_dv_completa.csv para Dataverse)")
    ap.add_argument("--img", nargs="+", default=None,
                    help="imágenes a mostrar (parte del nombre de archivo); si no se pasa, una PCOS con "
                         "muchos folículos y una sana típica del conjunto de reporte de --mascaras")
    ap.add_argument("--seg-metodo", default="multiotsu")
    ap.add_argument("--seg-filtro", default="wiener3")
    ap.add_argument("--seg-contraste", default="ninguno")
    ap.add_argument("--filtros-comp", nargs="+", default=["mediana5", "gauss1.0"],
                    help="filtros que se comparan con el elegido en p2")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU mínimo para dar por encontrado un folículo (p7)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--sin-titulo", action="store_true", help="sin títulos dentro de las figuras")
    ap.add_argument("--salida", default="exploracion/reports/proceso")
    args = ap.parse_args()
    estilo()
    out = ROOT / args.salida
    out.mkdir(parents=True, exist_ok=True)
    print("Figuras del proceso:")
    figuras_proceso(args, out)


if __name__ == "__main__":
    main()