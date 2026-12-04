"""Diagnóstico de los folículos que se pierden y prueba de umbrales de aceptación más flexibles.
Usa las máscaras sobre la imagen completa (mascaras_dv_completa.csv).
Compara 3 juegos de umbrales:
    originales:     contraste 30, solidez 0,85, circularidad 0,5, área máx. 5%.
    contraste 25:   se mantiene todo, solo cambia el contraste a 25.
    v2:             contraste 25, solidez 0,75, circularidad 0,4, área máx. 8%.
Comandos:
    diagnostico:    explica qué paso con cada folículo manual, con los umbrales originales y con v2 (umbrales relajados).
    barrido:        prueba 27 combinaciones de solidez x contacto x circularidad,
                    elige en 'ajuste' y confirma en 'reporte'.
    resumen:        métricas con los 3 juegos de umbrales.

Uso (desde la raíz):
    python exploracion/recall_segmentacion.py diagnostico
    python exploracion/recall_segmentacion.py barrido
    python exploracion/recall_segmentacion.py resumen
"""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "procesamiento"))
import segmentacion as seg

MASCARAS = ROOT / "mascaras_dv_completa.csv"
# se prueba primero con los umbrales originales y contraste 25
# v2 son los umbrales default actuales de segment_detalle
BASE = dict(metodo="multiotsu", filtro="wiener3", contraste="ninguno",
            **{**seg.UMBRALES_ORIGINALES, "contraste_min": 25})
V2 = {k: v for k, v in dict(seg.UMBRALES_ORIGINALES, area_max_frac=0.08, circ_min=0.4,
                            solidez_min=0.75, contraste_min=25).items()}


def cargar(conjunto):
    """Lee las máscaras manuales de un conjunto.
    Devuelve una lista de (fila del CSV, folículos manuales recortados en la zona, zona)."""
    with open(MASCARAS, encoding="utf-8") as f:
        filas = [r for r in csv.DictReader(f) if conjunto == "todos" or r["conjunto"] == conjunto]
    out = []
    for r in filas:
        gt = seg.leer_mascara(r)        # etiquetas de los folículos manuales
        zl = int(r.get("zlado") or 0)
        zona = np.ones(gt.shape, bool)
        if zl > 0:
            zx, zy = int(r["zx"]), int(r["zy"])
            zona = np.zeros(gt.shape, bool)
            zona[zy:zy + zl, zx:zx + zl] = True
        # se evalúa dentro de la zona (recorte)
        # por lo que quedan los folículos con al menos la mitad de su área dentro de ella
        out.append((r, seg.recortar_a_zona(gt, zona), zona))
    return out


def evaluar(datos, **kw):
    """Segmenta cada imagen y la compara con su máscara manual.
    Parte de la configuración base (multi-Otsu + Wiener 3x3 con los umbrales de "contraste 25")
    y reemplaza los umbrales que se pasen como argumentos de la función.
    Devuelve:
        dice:   Dice promedio por imagen
        P, R:   precisión y recall por folículo, sumando todas las imágenes
        F1:     combinación de P y R
        dn:     error absoluto medio de los conteos por imagen
        sesgo:  automático-manual, se saca el promedio
    """
    dices, tp_gt, tp_pr, n_gt, n_pr, dn, sesgo = [], 0, 0, 0, 0, [], []
    for r, gt, zona in datos:
        # los valores de kw (argumentos) reemplazan a los de BASE
        d = seg.segment_detalle(ROOT / r["imagen"], tam=int(r["tam"]), **{**BASE, **kw})
        pred = seg.recortar_a_zona(d["labels"], zona)
        dices.append(seg.metricas_mascara(pred > 0, gt > 0)["dice"])
        # cuenta, por imagen, manuales, automáticos, manuales encontrados, automáticos correctos
        n_gt_i, n_pr_i, tp_gt_i, tp_pr_i = seg.deteccion_foliculos(pred, gt, 0.5)
        n_gt += n_gt_i
        n_pr += n_pr_i
        tp_gt += tp_gt_i
        tp_pr += tp_pr_i
        dn.append(abs(n_pr_i - n_gt_i))
        sesgo.append(n_pr_i - n_gt_i)
    P = tp_pr / max(n_pr, 1)
    R = tp_gt / max(n_gt, 1)
    return dict(dice=np.mean(dices), P=P, R=R, F1=2 * P * R / max(P + R, 1e-9),
                dn=np.mean(dn), sesgo=np.mean(sesgo))


def diagnostico_con(params, titulo):
    """Clasifica cada folículo manual según qué pasó en la segmentación con los umbrales determinados,
    y cuenta cuántos hay de cada tipo y su área mediana.
    Se revisa en el siguiente orden y se asigna el primer caso que se cumple:
        detectado:  algún folículo automático lo cubre con IoU ≥ 0,5
        forma:      se superpone con algún automático, pero con IoU < 0,5
        rechazado:  al menos el 30 % de su área cae en zonas oscuras que los criterios descartaron
        no_oscuro:  no quedó como candidato (el umbral no lo marcó o se perdió en algún otro paso)
    """
    print(f"\n== {titulo}")
    datos = cargar("todos")
    cuenta = dict(detectado=0, no_oscuro=0, rechazado=0, forma=0)
    areas = dict(no_oscuro=[], rechazado=[], forma=[])
    for r, gt, zona in datos:
        d = seg.segment_detalle(ROOT / r["imagen"], tam=int(r["tam"]),
                               metodo="multiotsu", filtro="wiener3", contraste="ninguno", **params)
        pred = seg.recortar_a_zona(d["labels"], zona)   # folículos automáticos aceptados
        rech = d["rechazos"]
        for i in np.unique(gt[gt > 0]):     # recorre folículos manuales
            m = gt == i
            # se calcula IoU con cada folículo automático que tiene contacto
            ious = []
            for j in np.unique(pred[(pred > 0) & m]):
                p = pred == j
                ious.append((m & p).sum() / (m | p).sum())
            if ious and max(ious) >= 0.5:
                cuenta["detectado"] += 1
            elif ious:
                cuenta["forma"] += 1; areas["forma"].append(int(m.sum()))
            elif (m & rech).sum() >= 0.3 * m.sum():
                cuenta["rechazado"] += 1; areas["rechazado"].append(int(m.sum()))
            else:
                cuenta["no_oscuro"] += 1; areas["no_oscuro"].append(int(m.sum()))
    tot = sum(cuenta.values())
    print(f"Folículos manuales: {tot}")
    for k, v in cuenta.items():
        # devuelve el área mediana de folículos que se pierden por cada tipo
        extra = f"  (área mediana {np.median(areas[k]):.0f} px)" if k in areas and areas[k] else ""
        print(f"  {k:10s} {v:4d}  {100 * v / tot:5.1f}%{extra}")


def diagnostico():
    """Corre el diagnóstico con los umbrales y con v2."""
    diagnostico_con(seg.UMBRALES_ORIGINALES, "umbrales ORIGINALES (contraste 30, solidez 0,85, circ. 0,5, área 5%)")
    diagnostico_con(V2, "pipeline v2 final (contraste 25, solidez 0,75, circ. 0,4, área 8%)")


def barrido():
    """Prueba 27 combinaciones de solidez x contacto x circularidad, partiendo de la configuración "contraste 25".
    Elige la mejor en el conjunto de ajuste (mayor F1 + Dice) y la compara con la de partida en el conjunto de reporte."""
    aj, rp = cargar("ajuste"), cargar("reporte")
    # grilla de umbrales [solidez máxima, contacto máximo, circularidad mínima]
    grilla = list(itertools.product([0.85, 0.75, 0.65], [0.25, 0.40, 0.60], [0.50, 0.40, 0.30]))
    filas = []
    for sol, con, cir in grilla:
        kw = dict(solidez_min=sol, contacto_max=con, circ_min=cir)
        m = evaluar(aj, **kw)
        filas.append((kw, m))
        print(f"solidez>={sol:.2f} contacto<={con:.2f} circ>={cir:.2f} | ajuste Dice {m['dice']:.3f} "
              f"P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} |dn| {m['dn']:.2f} sesgo {m['sesgo']:+.2f}",
              flush=True)
    # combinación de partida (los valores originales de esos 3 umbrales)
    base = [f for f in filas if f[0] == dict(solidez_min=0.85, contacto_max=0.25, circ_min=0.50)][0]
    # mejor se define como mayor Dice y F1 en el conjunto de ajuste
    mejor = max(filas, key=lambda f: f[1]["F1"] + f[1]["dice"])
    print("\nActual :", {k: round(v, 3) for k, v in base[1].items()})
    print("Mejor  :", mejor[0], {k: round(v, 3) for k, v in mejor[1].items()}, "(en ajuste)")
    # se hace la confirmación en reporte para ver si la mejora se mantiene en otro conjunto no utilizado para elegir
    print("\nConfirmación en 'reporte' (no se usó para elegir):")
    for nom, kw in (("actual", base[0]), ("mejor", mejor[0])):
        m = evaluar(rp, **kw)
        print(f"  {nom:6s} {kw} Dice {m['dice']:.3f} P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} "
              f"|dn| {m['dn']:.2f} sesgo {m['sesgo']:+.2f}")


def resumen():
    """Tabla antes/después sobre todas las imágenes anotadas, con los 3 juegos de umbrales."""
    t = cargar("todos")
    print(f"{'pipeline':44s} Dice   Prec.  Recall F1     |dn|   sesgo")
    for nombre, kw in (("original (cont.30, sol. 0,85, circ. 0,5, área 5%)", seg.UMBRALES_ORIGINALES),
                       ("solo contraste_min = 25", dict(seg.UMBRALES_ORIGINALES, contraste_min=25)),
                       ("v2 final (25 / 0,75 / 0,4 / 8%)", V2)):
        m = evaluar(t, **kw)
        print(f"{nombre:44s} {m['dice']:.3f}  {m['P']:.3f}  {m['R']:.3f}  {m['F1']:.3f}  "
              f"{m['dn']:.2f}   {m['sesgo']:+.2f}")


if __name__ == "__main__":
    {"diagnostico": diagnostico, "barrido": barrido, "resumen": resumen}[
        sys.argv[1] if len(sys.argv) > 1 else "diagnostico"]()
