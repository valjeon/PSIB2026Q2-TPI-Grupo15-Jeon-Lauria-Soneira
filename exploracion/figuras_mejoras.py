"""Figuras del pipeline paso a paso sobre ecografías concretas (de las mejoras).

Repite la segmentación de segmentacion.py guardando cada paso intermedio y verifica que el resultado
coincida con segment_detalle. Por cada ecografía guarda en exploracion/reports/proceso/<imagen>/:

  p1    preprocesamiento: marcas, inpainting, recorte, 256x256 y abanico
  p2    filtro de speckle: sin filtrar, filtro elegido y otros, con un recorte ampliado
  p3    multi-otsu: histograma del abanico con los umbrales y las 3 clases
  p4    los 8 pasos de la segmentación: umbral, morfología, re-umbral, borde, distancia, watershed, criterios de folículos aceptados
  p5    cada candidato: aceptado o el criterio por el que se rechazó
  p6    folículos numerados, estroma y anillos de interfaz (de dónde salen las características)
  p7    comparación con la máscara manual: encontrados, falsos positivos y perdidos
y resumen_pipeline.png, con una fila por ecografía y una columna por etapa.

Necesita data/clean/ y, para p7 y para elegir las imágenes automáticamente, un CSV de máscaras.

Uso (desde la raíz):
    python exploracion/figuras_mejoras.py --mascaras mascaras_dv_completa.csv
    python exploracion/figuras_mejoras.py --mascaras mascaras_dv_completa.csv --img dv_pco_3 dv_normal_23."""

from collections import Counter
from pathlib import Path
import argparse
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, segmentation
from skimage import filters as sk_filters

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "procesamiento"))

import segmentacion as seg
from preprocesamiento import (a_gris, filtrar, leer, mascara_marcas,
                              quitar_marcas, recortar_util)
from segmentacion import leer_mascara, mascara_relleno, metricas_mascara, recortar_a_zona
from figuras import (C_PCOS, C_SANA, INK, INK2, MUTED, NOMBRE_CLASE, ROOT, estilo,
                     fuente_de, guardar, leer_csv, nombre_fuente, titulo)


def _coma(x, dec=2):
    # pasa los números a dec decimales y con coma (,)
    return f"{x:.{dec}f}".replace(".", ",")


VERDE, ROJO, AMARILLO, CELESTE = "#00a844", "#e53935", "#fdd835", "#00b0ff"
COLOR_MOTIVO = {    # se usa en p5, color y texto de la leyenda según el motivo por el que se rechazó cada candidato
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
    # pinta cada región etiquetada con un color distintos, sobre la ecografía base en gris
    rgb = np.dstack([base] * 3).astype(np.float32) / 255
    ids = np.unique(lab[lab > 0])
    if len(ids):
        pal = plt.get_cmap("tab20")(np.random.default_rng(seed).permutation(20))[:, :3]
        for k, i in enumerate(ids):
            m = lab == i
            rgb[m] = (1 - alpha) * rgb[m] + alpha * pal[k % 20]   # permite que se vea la ecografía de abajo
    return rgb


def _contorno(ax, m, color, lw=1.6, ls="solid"):
    # dibuja los bordes de la máscara binaria m
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def _relleno(ax, m, color, alpha=0.4):
    # rellena la máscara binaria m con un color semitransparente
    if m.any():
        ax.imshow(np.ma.masked_where(~m, m), cmap=matplotlib.colors.ListedColormap([color]),
                  alpha=alpha, interpolation="nearest")


def _panel(ax, img, tit, cmap="gray"):
    # muestra una imagen en un panel, con título y sin ejes
    if img.ndim == 2:
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(img, interpolation="nearest")
    ax.set_title(tit, fontsize=11.5, fontweight="normal", loc="center")
    ax.axis("off")


def _n_reg(lab):
    # texto con la cantidad de regiones etiquetadas que hay (sin contar el fondo)
    n = len(np.unique(lab[lab > 0]))
    return f"{n} {'región' if n == 1 else 'regiones'}"


def segmentar_con_pasos(entrada, filtro="wiener3", contraste="ninguno", metodo="multiotsu", tam=256,
                        area_min=80, area_max_frac=0.08, circ_min=0.40, solidez_min=0.75,
                        elong_min=0.35, contraste_min=25, contacto_max=0.25, anillo=4,
                        sigma_umbral=2.0, min_dist=7):
    """Repite paso a paso lo que hace seg.segment_detalle, con sus mismos valores por defecto.
    Devuelve (d, pasos):
        d:      el resultado final, con las mismas claves que segment_detalle (base, pre, roi,
                labels, mask, rechazos, n_foliculos).
        pasos:  cada resultado intermedio y el motivo de rechazo de cada candidato.
    Al final se compara con segment_detalle, para asegurar que las figuras muestran lo mismo
    que hace el pipeline."""

    pasos = {}
    # 1. imagen base, abanico y filtro (igual que en segment_detalle)
    g = seg.base_aspecto(entrada, tam)  # 256 px
    roi = seg.mascara_abanico(g)
    pre = seg.preprocesar_roi(g, roi, filtro, contraste)    # filtro speckle + contraste

    # 2. umbral: candidatos son los píxles más oscuros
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

    # 3. limpieza: apertura + cierre + relleno
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = ndi.binary_fill_holes(m)
    lab = measure.label(m)
    pasos["morfologia"] = lab.copy()

    # 4. re-umbral: las regiones grandes, alargadas o con entrantes se vuelven a umbralizar 
    #    con un Otsu solo para esa región
    lab = seg._reumbralar(lab, pre, area_max_frac * roi.sum(), elong_min, area_min, k)
    pasos["reumbral"] = lab.copy()

    # 5. se descartan las regiones que tocan el borde del abanico
    lab = segmentation.clear_border(lab, mask=roi)
    pasos["sin_borde"] = lab.copy()

    # 6. Watershed
    if lab.max() > 0:
        # transformada de la distancia (suavizada)
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(lab > 0), 1)
        # un marcador por pico, separados por al menos min_dist px
        picos = feature.peak_local_max(dist, min_distance=min_dist, labels=lab, exclude_border=False)
        marc = np.zeros(lab.shape, np.int32)
        marc[tuple(picos.T)] = np.arange(1, len(picos) + 1)
        # las regiones sin ningún pico no pasan por watershed y conservan su forma
        sin_pico = (lab > 0) & ~np.isin(lab, np.unique(lab[marc > 0]))
        lab = segmentation.watershed(-dist, marc, mask=(lab > 0) & ~sin_pico)
        pasos.update(distancia=dist, picos=picos)
        if sin_pico.any():
            extra = measure.label(sin_pico)
            lab[extra > 0] = extra[extra > 0] + lab.max()
    pasos["watershed"] = lab.copy()

    # 7. criterios de aceptación, guardando el motivo de cada rechazo
    area_max = area_max_frac * roi.sum()
    final = np.zeros(lab.shape, np.int32)   # folículos aceptados, se numeran
    rechazos = np.zeros(lab.shape, np.int32)    # candidatos rechazados
    ka = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * anillo + 1, 2 * anillo + 1))
    libre = roi & (lab == 0)    # parte del abanico sin regiones oscuras
    oscuro_total = lab > 0      # todas las regiones oscuras
    prefl = pre.astype(np.float32)
    motivos, k_id = {}, 0
    for r in measure.regionprops(lab):
        if r.perimeter == 0:
            continue
        circ = 4 * np.pi * r.area / r.perimeter ** 2
        elong = r.axis_minor_length / max(r.axis_major_length, 1e-6)
        # se guarda el primer candidato que falla, en este orden de motivos
        motivo = ("área chica" if r.area < area_min else "área grande" if r.area > area_max
                  else "circularidad" if circ < circ_min else "solidez" if r.solidity < solidez_min
                  else "elongación" if elong < elong_min else "")
        if not motivo:
            # anillo de 'anillo' px alrededor del folículo candidato
            m_r = (lab == r.label).astype(np.uint8)
            anillo_r = cv2.dilate(m_r, ka).astype(bool) & (m_r == 0) & roi
            fuera = anillo_r & libre    # solo la parte del anillo que no toca otras regiones oscuras
            contacto = (anillo_r & oscuro_total).sum() / max(anillo_r.sum(), 1)
            if not (fuera.sum() > 0 and contacto <= contacto_max):
                motivo = "contacto"
            # el tejido que rodea al candidato debe ser al menos 'contraste_min' grises más claro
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


def p1_preprocesamiento(ruta, d, args, out):
    """Figura p1: original --> marcas detectadas --> inpainting --> recorte --> 256x256 --> abanico ecográfico.
    Repite los pasos de preprocesamiento para poder mostrarlos."""
    rgb = leer(ruta)
    marcas = mascara_marcas(rgb) > 0    # detecta anotaciones de color y blancas en la ecografía
    sin_marcas = quitar_marcas(rgb)[0]  # gris + inpainting sobre esas marcas
    recorte = recortar_util(sin_marcas) # rectángulo con el abanico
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
    """Figura p2: la imagen sin filtrar, con el filtro elegido y con otros filtros para comparar (--filtros-comp).
    Devuelve la imagen entera y un recorte ampliado."""
    g, roi = d["base"], d["roi"]
    otros = [f for f in args.filtros_comp if f != args.seg_filtro]  # toma otro filtro sin repetir el elegido
    imgs = [("Sin filtrar", g), (f"{args.seg_filtro} (elegido)", d["pre"])] + [(f, filtrar(g, f)) for f in otros]
    # el recorte se hace en un cuadrado dentro del abanico con más folículos segmentados
    # si no hay folículos, se toma el centro del abanico
    if d["mask"].any():
        ys, xs = np.where(d["mask"])
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        dist = ndi.distance_transform_edt(roi)
        cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
    y0 = int(np.clip(cy - lado // 2, 0, g.shape[0] - lado))
    x0 = int(np.clip(cx - lado // 2, 0, g.shape[1] - lado))
    fig, axs = plt.subplots(2, len(imgs), figsize=(3.6 * len(imgs), 7.4))
    for j, (t, im) in enumerate(imgs):
        _panel(axs[0, j], im, t)
        # se marca en amarillo el recorte
        axs[0, j].add_patch(plt.Rectangle((x0, y0), lado, lado, fill=False, edgecolor=AMARILLO, linewidth=1.6))
        _panel(axs[1, j], im[y0:y0 + lado, x0:x0 + lado], f"Ampliación ({lado} × {lado} px)")
    fig.tight_layout()
    guardar(fig, out / "p2_filtro_speckle.png", args)


def p3_multiotsu(d, pasos, args, out):
    """Figura p3: cómo decide multi-otsu.
    Izquierda: histograma del abanico (de la imagen filtrada y suavizada) con los umbrales y las 3 clases.
    Centro: cada píxel pintado según su clase.
    Derecha: la clase más oscura (candidatos a folículos)."""
    suave, roi, t = pasos["suave"], d["roi"], pasos.get("umbrales", [])
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    # hitograma con las 3 clases
    v = suave[roi]
    a0.hist(v, bins=128, range=(0, 256), color=MUTED, edgecolor="none")
    lim = [0] + list(t) + [256]     # límites de las clases
    tonos = ["#1565c0", "#90a4ae", "#eceff1"]
    nombres = ["oscura (folículos)", "intermedia (estroma)", "brillante (tejido brillante)"]
    for i in range(len(lim) - 1):
        a0.axvspan(lim[i], lim[i + 1], color=tonos[min(i, 2)], alpha=0.22, zorder=0,
                   label=f"Clase {nombres[min(i, 2)]}" if len(t) == 2 else None)
    # t1 define los folículos; t2 separa el estroma del tejido brillante
    for k, ti in enumerate(t):
        a0.axvline(ti, color=INK, linewidth=2 if k == 0 else 1.2, linestyle="-" if k == 0 else "--")
        a0.text(ti + 2, a0.get_ylim()[1] * 0.92, f"t{k + 1} = {ti:.0f}", fontsize=11, color=INK)
    a0.set_xlabel("Nivel de gris dentro del abanico (filtrada y suavizada, σ = 2)")
    a0.set_ylabel("Píxeles")
    a0.set_xlim(0, 255)
    if len(t) == 2:
        a0.legend(loc="upper right", fontsize=10)
    titulo(a0, "Multi-Otsu (3 clases): se queda con la más oscura", args)
    # imágen con cada píxel pintado según su clase
    clases = np.zeros(suave.shape, np.uint8)
    for ti in t:
        clases += (suave >= ti).astype(np.uint8)
    rgb = np.full(suave.shape + (3,), 0.12)     # fuera del abanico se ve de un gris muy oscuro
    for i in range(len(t) + 1):
        rgb[(clases == i) & roi] = matplotlib.colors.to_rgb(tonos[min(i, 2)])
    _panel(a1, rgb, "Clases dentro del abanico")
    _contorno(a1, roi, INK2, 1)
    # se marca la clase oscura (candidatos) sobre la imagen filtrada
    _panel(a2, d["pre"], "Clase oscura (binaria)")
    _relleno(a2, pasos["umbral_bin"], "#1565c0", 0.55)
    fig.tight_layout()
    guardar(fig, out / "p3_multiotsu.png", args)


def p4_segmentacion(d, pasos, args, out):
    """Figura p4: los 8 pasos de la segmentación, desde la imagen filtrada hasta los folículos aceptados."""
    g = d["base"]
    ws = pasos.get("watershed", pasos["sin_borde"])
    fig, axs = plt.subplots(2, 4, figsize=(17, 9.2))
    a = axs.ravel()     # se compone de 8 paneles
    # 1. imagen filtrada y suavizada, con el contorno del abanico
    _panel(a[0], pasos["suave"], f"1. Filtrada ({args.seg_filtro})\ny suavizada (σ = 2)")
    _contorno(a[0], d["roi"], CELESTE, 1.2)
    # 2. lo que marca el umbral
    _panel(a[1], d["pre"], "2. Umbral multi-Otsu:\nclase oscura")
    _relleno(a[1], pasos["umbral_bin"], "#1565c0", 0.55)
    # 3. después de la limpieza morfológica (apertura + cierre + relleno)
    _panel(a[2], _colores_etiquetas(pasos["morfologia"], g),
           f"3. Apertura + cierre + relleno\n{_n_reg(pasos['morfologia'])}")
    # 4. después de re-umbralizar
    _panel(a[3], _colores_etiquetas(pasos["reumbral"], g),
           f"4. Re-umbral (Otsu local) de\nregiones grandes o irregulares · {_n_reg(pasos['reumbral'])}")
    quitadas = (pasos["reumbral"] > 0) & (pasos["sin_borde"] == 0)
    # 5. regiones eliminadas por tocar el borde del abanico
    _panel(a[4], _colores_etiquetas(pasos["sin_borde"], g),
           f"5. Sin las que tocan el borde\ndel abanico · {_n_reg(pasos['sin_borde'])}")
    _contorno(a[4], quitadas, INK2, 1.2, "dashed")
    # 6. transformada de la distancia, y picos que usa watershed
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
    # 7. después de watershed
    _panel(a[6], _colores_etiquetas(ws, g), f"7. Watershed: separa\nfolículos pegados · {_n_reg(ws)}")
    # 8. resultados: folículos aceptados en rojo, rechazados en amarillo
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
    """Figura p5: cada candidato coloreado según si se aceptó o por qué se rechazó, 
    con la cantidad rechazada por motivo y las reglas de aceptación.
    Cada candidato muestra un solo motivo, correspondiente al primer criterio que no cumple, 
    en el orden área, circularidad, solidez, elongación, contacto y contraste."""
    ws = pasos.get("watershed", pasos["sin_borde"])
    mot = pasos["motivos"]
    cuenta = Counter(mot.values())  # cuenta de candidatos rechazados por motivo
    # muestra los candidatos sobre la ecografía
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 0.85]})
    _panel(a0, d["base"], "")
    for lab_id, m in mot.items():
        reg = ws == lab_id
        _relleno(a0, reg, COLOR_MOTIVO[m], 0.5)
        _contorno(a0, reg, COLOR_MOTIVO[m], 1.4)
    _contorno(a0, d["roi"], INK2, 0.8, "dashed")
    titulo(a0, "Candidatos: aceptados y rechazados", args)
    # leyenda con la cuenta de cada motivo y las reglas de aceptación
    a1.axis("off")
    filas = [k for k in COLOR_MOTIVO if cuenta.get(k)]
    for i, k in enumerate(filas):
        y = 0.95 - i * 0.085
        a1.add_patch(plt.Rectangle((0.0, y - 0.025), 0.05, 0.05, color=COLOR_MOTIVO[k], transform=a1.transAxes))
        a1.text(0.08, y, f"{TEXTO_MOTIVO[k]}: {cuenta[k]}", transform=a1.transAxes, va="center", fontsize=12.5,
                fontweight="bold" if k == "" else "normal")
    # reglas con umbrales decididos a mano
    reglas = ("Se acepta si: 80 px ≤ área ≤ 8 % del abanico, circularidad ≥ 0,40,\n"
              "solidez ≥ 0,75, eje menor/mayor ≥ 0,35, ≤ 25 % del anillo de 4 px\n"
              "tocando otras zonas oscuras y entorno ≥ 25 niveles más brillante.")
    a1.text(0.0, 0.95 - len(filas) * 0.085 - 0.05, reglas, transform=a1.transAxes, va="top", fontsize=11, color=INK2)
    fig.tight_layout()
    guardar(fig, out / "p5_criterios_candidatos.png", args)


def p6_regiones(d, args, out, margen_estroma=3, ancho_anillo=4):
    """Figura p6: las regiones de las que salen las características de texturas.py.
    Características: folículos numerados, estroma (GLCM, brillo y entropía) y anillo 
    alrededor de cada folículo (contraste, CNR y gradiente de la interfaz)."""
    g, roi, mask, lab = d["base"], d["roi"], d["mask"], d["labels"]
    # estroma: abanico menos los folículos agrandados
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margen_estroma + 1,) * 2)
    estroma = roi & ~cv2.dilate(mask.astype(np.uint8), k3).astype(bool)
    # anillos: no deben incluir otros folículos
    k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ancho_anillo + 1,) * 2)
    anillos = cv2.dilate(mask.astype(np.uint8), k4).astype(bool) & ~mask & roi  # = "fuera" de metricas_foliculos
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.6))
    # 1. folículos numerados
    _panel(axs[0], g, f"Folículos numerados ({d['n_foliculos']})")
    _contorno(axs[0], roi, CELESTE, 1.2)
    for r in measure.regionprops(lab):
        _contorno(axs[0], lab == r.label, ROJO, 1.5)
        axs[0].text(r.centroid[1], r.centroid[0], str(r.label), color=AMARILLO, fontsize=9, ha="center",
                    va="center", fontweight="bold")
    # 2. folículos (rojo) y estroma (verde)
    _panel(axs[1], g, f"Folículos y estroma\n(estroma = abanico − folículos dilatados {margen_estroma} px)")
    _relleno(axs[1], estroma, VERDE, 0.32)
    _relleno(axs[1], mask, ROJO, 0.5)
    _contorno(axs[1], d["rechazos"], AMARILLO, 1.1)
    # 3. anillos de interfaz (celeste)
    _panel(axs[2], g, f"Interfaz: anillo de {ancho_anillo} px alrededor\nde cada folículo (contraste, CNR, gradiente)")
    _relleno(axs[2], anillos, CELESTE, 0.55)
    _contorno(axs[2], mask, ROJO, 1.3)
    fig.legend(handles=[Patch(color=ROJO, label="Folículo"), Patch(color=VERDE, alpha=0.5, label="Estroma (GLCM, brillo, entropía)"),
                        Patch(color=CELESTE, label="Anillo de interfaz"), Patch(facecolor="none", edgecolor=AMARILLO, label="Zona oscura rechazada")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar(fig, out / "p6_regiones_caracteristicas.png", args)


def _emparejar(pred_lab, gt_lab, iou_min):
    """Empareja cada folículo automático con el manual que corresponde al mismo folículo (si es que se marcó).
    Se evalúa si IoU ≥ iou_min.
    Devuelve las etiquetas automáticas (ip) y manuales (ig), y cuáles de ellas tienen pareja (ok_p, ok_g)."""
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
    """Figura p7: comparación con la máscara manual. Cuáles folículos coinciden entre manuales
    y automáticos (verde oscuro), cuáles son falsos positivos (rojo) y cuáles se perdieron (borde celeste punteado),
    con Dice y los conteos."""
    gt = leer_mascara(r)    # etiquetas de la máscara manual
    if gt.shape != d["labels"].shape:
        return print(f"    p7: la máscara manual mide {gt.shape} y la imagen {d['labels'].shape}; se saltea")
    # región evaluada (ROI o toda la imágen)
    zona = np.ones(gt.shape, bool)
    zlado = int(r.get("zlado") or 0)
    if zlado > 0:
        zona[:] = False
        zx, zy = int(r["zx"]), int(r["zy"])
        zona[zy:zy + zlado, zx:zx + zlado] = True
    # se quedan los folículos con al menos la mitad de su área dentro de la zona
    gt_lab, pred_lab = recortar_a_zona(gt, zona), recortar_a_zona(d["labels"], zona)
    ip, ig, ok_p, ok_g = _emparejar(pred_lab, gt_lab, args.iou)
    dice = metricas_mascara(pred_lab > 0, gt_lab > 0)["dice"]

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.8))
    # manual (verde) y automática (rojo)
    _panel(axs[0], d["base"], f"Manual ({len(ig)} folículos)")
    _relleno(axs[0], gt_lab > 0, VERDE, 0.4)
    _contorno(axs[0], gt_lab > 0, VERDE, 1.6)
    _panel(axs[1], d["base"], f"Automática ({len(ip)} folículos)")
    _relleno(axs[1], pred_lab > 0, ROJO, 0.4)
    _contorno(axs[1], pred_lab > 0, ROJO, 1.6)
    # encontrados: manuales con pareja ; aciertos: automáticos con pareja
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
    # región evaluada
    for ax in axs:
        if zlado > 0 and zlado < gt.shape[0]:
            ax.add_patch(plt.Rectangle((int(r["zx"]), int(r["zy"])), zlado, zlado, fill=False,
                                       edgecolor=AMARILLO, linewidth=1.4, linestyle="--"))
    fig.legend(handles=[Patch(color="#2e7d32", label="Automático que coincide con uno manual"),
                        Patch(color=ROJO, label="Automático sin par (falso positivo)"),
                        Line2D([], [], color=CELESTE, linestyle="--", linewidth=2, label="Manual no encontrado")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar(fig, out / "p7_deteccion_vs_manual.png", args)


def resumen_pipeline(casos, args, out):
    """Una fila por ecografía y una columna por etapa (original, filtrada, umbral, candidatos,
    folículos aceptados y estroma)."""
    cols = ["Original", f"Preprocesada\n({args.seg_filtro})", "Umbral multi-Otsu", "Candidatos\n(tras watershed)",
            "Folículos aceptados\ny rechazados", "Folículos y estroma"]
    fig, axs = plt.subplots(len(casos), len(cols), figsize=(3.1 * len(cols), 3.25 * len(casos) + 0.5), squeeze=False)
    # se define como estroma al abanico menos los folículos agrandados
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for i, (r, ruta, d, pasos) in enumerate(casos):
        g = d["base"]
        ws = pasos["watershed"]
        estroma = d["roi"] & ~cv2.dilate(d["mask"].astype(np.uint8), k3).astype(bool)
        _panel(axs[i, 0], leer(ruta), "")   # original
        _panel(axs[i, 1], d["pre"], "")     # filtrada
        _panel(axs[i, 2], d["pre"], "")     # umbral de candidatos
        _relleno(axs[i, 2], pasos["umbral_bin"], "#1565c0", 0.55)
        _panel(axs[i, 3], _colores_etiquetas(ws, g), "")    # candidatos, cada uno con un color distinto
        _panel(axs[i, 4], g, "")        # aceptados en rojo y rechazados en amarillo
        _relleno(axs[i, 4], d["mask"], ROJO, 0.45)
        _contorno(axs[i, 4], d["mask"], ROJO, 1.4)
        _contorno(axs[i, 4], d["rechazos"], AMARILLO, 1.1)
        axs[i, 4].text(0.5, -0.03, f"{d['n_foliculos']} {'folículo' if d['n_foliculos'] == 1 else 'folículos'}", transform=axs[i, 4].transAxes,
                       ha="center", va="top", fontsize=11)
        _panel(axs[i, 5], g, "")        # folículos en rojo y estroma en verde
        _relleno(axs[i, 5], estroma, VERDE, 0.32)
        _relleno(axs[i, 5], d["mask"], ROJO, 0.5)
        # el rótulo de la fila indica la clase y la fuente de la imagen
        cl = r["clase"] if r else ("infected" if "infected" in str(ruta) and "notinfected" not in str(ruta) else "notinfected")
        axs[i, 0].text(-0.05, 0.5, f"{NOMBRE_CLASE.get(cl, cl)}\n{nombre_fuente(fuente_de(Path(ruta).name))}",
                       transform=axs[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=12.5,
                       fontweight="bold", color=C_PCOS if cl == "infected" else C_SANA)
    for j, t in enumerate(cols):
        axs[0, j].set_title(t, fontsize=12, fontweight="normal", loc="center")
    fig.tight_layout(h_pad=1.6)
    guardar(fig, out / "resumen_pipeline.png", args)


def _ejemplos(n_por_clase, args, conjunto="reporte"):
    """Elige automáticamente las imágenes para mostrar, selecciona, entre las que tienen folículos
    marcados manualmente,
        PCOS: la que tiene más folículos marcados.
        sana: la más típica, con la cantidad de folículos más cercana a la mediana de las sanas.
    Si hay empates se ordena por nombre."""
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
            fs.sort(key=lambda r: (-int(r["n_foliculos"]), r["imagen"]))    # por orden de cantidad de folículos
        else:
            med = np.median([int(r["n_foliculos"]) for r in fs])
            fs.sort(key=lambda r: (abs(int(r["n_foliculos"]) - med), r["imagen"]))  # por orden de más cercano a la mediana
        out += fs[:n_por_clase]
    return out


def _casos_proceso(args):
    """Determina qué imágenes procesar.
    Devuelve una lista de (fila del CSV de máscaras o None, ruta).
    Con --img: cada valor que se le pasa es parte del nombre del archivo. Se busca primero en el CSV de
               máscaras, y sino está ahí se busca en data/clean/.
    Sin --img: una PCOS y una sana elegida automáticamente por _ejemplos."""
    filas = leer_csv(ROOT / args.mascaras) or []
    casos = []
    if args.img:
        for clave in args.img:
            # se toma la primer imagen del CSV de máscaras cuyo nombre contiene la clave que se le pasó
            r = next((x for x in filas if clave in x["imagen"] and (ROOT / x["imagen"]).exists()), None)
            if r is not None:
                casos.append((r, ROOT / r["imagen"]))
                continue
            # si no tiene máscara, se busca en data/clean/
            # si pasa esto no se podrá hacer la figura p7
            cand = sorted(p for p in (ROOT / "data" / "clean").rglob("*") if clave in p.name)
            if cand:
                casos.append((None, cand[0]))
            else:
                print(f"  --img: no encontré '{clave}' en {args.mascaras} ni en data/clean/")
    else:
        casos = [(r, ROOT / r["imagen"]) for r in (_ejemplos(1, args) or [])]
    return casos


def figuras_proceso(args, out):
    """Genera todas las figuras de cada imagen en out/<imagen>/ y resumen_pipeline.png.
    Si una figura falla, se avisa y se sigue con las demás.
    p7 solo se hace si la imagen tiene máscara manual."""
    casos = _casos_proceso(args)
    if not casos:
        return print(f"  no hay imágenes: generá data/clean/ (limpieza.py), revisá --mascaras ({args.mascaras}) o pasá --img")
    resumen = []
    for r, ruta in casos:
        dest = out / ruta.stem      # una carpeta por imagen
        dest.mkdir(parents=True, exist_ok=True)
        print(f" {ruta.relative_to(ROOT)}")
        d, pasos = segmentar_con_pasos(ruta, filtro=args.seg_filtro, contraste=args.seg_contraste, metodo=args.seg_metodo)
        resumen.append((r, ruta, d, pasos))
        # se hacen figuras de p1 a p6
        for f, a in ((p1_preprocesamiento, (ruta, d)), (p2_filtro, (d,)), (p3_multiotsu, (d, pasos)),
                     (p4_segmentacion, (d, pasos)), (p5_criterios, (d, pasos)), (p6_regiones, (d,))):
            try:
                f(*a, args, dest)
            except Exception as e:
                print(f"    {f.__name__}: error ({type(e).__name__}: {e})")
        if r is not None:   # se evalúa si tiene la máscara manual para poder hacer p7
            try:
                p7_deteccion(r, d, args, dest)
            except Exception as e:
                print(f"    p7_deteccion: error ({type(e).__name__}: {e})")
    resumen_pipeline(resumen, args, out)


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