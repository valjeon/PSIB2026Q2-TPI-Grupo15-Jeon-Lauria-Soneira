"""Diagnóstico del recall de la segmentación y barrido de los filtros de candidatos.

1) diagnostico: para cada folículo manual NO detectado (ningún folículo automático con IoU >= 0.5)
   dice en qué etapa se perdió:
     - 'no_oscuro'  : la umbralización casi no lo marcó (menos del 30% de su área es región oscura)
     - 'rechazado'  : era una región oscura pero un filtro de forma/contacto/contraste la descartó
     - 'forma'      : se detectó algo ahí pero con IoU < 0.5 (contorno distinto al manual)
2) barrido: grilla de solidez_min x contacto_max x circ_min (resto igual al pipeline final).
   Se elige en el conjunto 'ajuste' y se confirma en 'reporte'.

Uso (desde la raíz del repo)
    python exploracion/recall_segmentacion.py diagnostico
    python exploracion/recall_segmentacion.py barrido
    python exploracion/recall_segmentacion.py resumen     # tabla original / contraste 25 / v2
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "procesamiento"))
import segmentacion as seg                                    # noqa: E402

MASCARAS = ROOT / "mascaras_dv_completa.csv"
# Punto de partida del diagnóstico y del barrido: umbrales ORIGINALES con contraste_min = 25
# (el primer ajuste). El pipeline final (v2) son los defaults actuales de segment_detalle.
BASE = dict(metodo="multiotsu", filtro="wiener3", contraste="ninguno",
            **{**seg.UMBRALES_ORIGINALES, "contraste_min": 25})
V2 = {k: v for k, v in dict(seg.UMBRALES_ORIGINALES, area_max_frac=0.08, circ_min=0.4,
                            solidez_min=0.75, contraste_min=25).items()}


def cargar(conjunto):
    with open(MASCARAS, encoding="utf-8") as f:
        filas = [r for r in csv.DictReader(f) if conjunto == "todos" or r["conjunto"] == conjunto]
    out = []
    for r in filas:
        gt = seg.leer_mascara(r)
        zl = int(r.get("zlado") or 0)
        zona = np.ones(gt.shape, bool)
        if zl > 0:
            zx, zy = int(r["zx"]), int(r["zy"])
            zona = np.zeros(gt.shape, bool)
            zona[zy:zy + zl, zx:zx + zl] = True
        out.append((r, seg.recortar_a_zona(gt, zona), zona))
    return out


def evaluar(datos, **kw):
    dices, tp_gt, tp_pr, n_gt, n_pr, dn, sesgo = [], 0, 0, 0, 0, [], []
    for r, gt, zona in datos:
        d = seg.segment_detalle(ROOT / r["imagen"], tam=int(r["tam"]), **{**BASE, **kw})
        pred = seg.recortar_a_zona(d["labels"], zona)
        dices.append(seg.metricas_mascara(pred > 0, gt > 0)["dice"])
        a, b, c, e = seg.deteccion_foliculos(pred, gt, 0.5)
        n_gt += a; n_pr += b; tp_gt += c; tp_pr += e
        dn.append(abs(b - a)); sesgo.append(b - a)
    P = tp_pr / max(n_pr, 1)
    R = tp_gt / max(n_gt, 1)
    return dict(dice=np.mean(dices), P=P, R=R, F1=2 * P * R / max(P + R, 1e-9),
                dn=np.mean(dn), sesgo=np.mean(sesgo))


def diagnostico_con(params, titulo):
    print(f"\n== {titulo}")
    datos = cargar("todos")
    cuenta = dict(detectado=0, no_oscuro=0, rechazado=0, forma=0)
    tam = dict(no_oscuro=[], rechazado=[], forma=[])
    for r, gt, zona in datos:
        d = seg.segment_detalle(ROOT / r["imagen"], tam=int(r["tam"]),
                               metodo="multiotsu", filtro="wiener3", contraste="ninguno", **params)
        pred = seg.recortar_a_zona(d["labels"], zona)
        rech = d["rechazos"]
        for i in np.unique(gt[gt > 0]):
            m = gt == i
            ious = []
            for j in np.unique(pred[(pred > 0) & m]):
                p = pred == j
                ious.append((m & p).sum() / (m | p).sum())
            if ious and max(ious) >= 0.5:
                cuenta["detectado"] += 1
            elif ious:
                cuenta["forma"] += 1; tam["forma"].append(int(m.sum()))
            elif (m & rech).sum() >= 0.3 * m.sum():
                cuenta["rechazado"] += 1; tam["rechazado"].append(int(m.sum()))
            else:
                cuenta["no_oscuro"] += 1; tam["no_oscuro"].append(int(m.sum()))
    tot = sum(cuenta.values())
    print(f"Folículos manuales: {tot}")
    for k, v in cuenta.items():
        extra = f"  (área mediana {np.median(tam[k]):.0f} px)" if k in tam and tam[k] else ""
        print(f"  {k:10s} {v:4d}  {100 * v / tot:5.1f}%{extra}")


def diagnostico():
    diagnostico_con(seg.UMBRALES_ORIGINALES, "umbrales ORIGINALES (contraste 30, solidez 0,85, circ. 0,5, área 5%)")
    diagnostico_con(V2, "pipeline v2 final (contraste 25, solidez 0,75, circ. 0,4, área 8%)")


def barrido():
    aj, rp = cargar("ajuste"), cargar("reporte")
    grilla = list(itertools.product([0.85, 0.75, 0.65], [0.25, 0.40, 0.60], [0.50, 0.40, 0.30]))
    filas = []
    for sol, con, cir in grilla:
        kw = dict(solidez_min=sol, contacto_max=con, circ_min=cir)
        m = evaluar(aj, **kw)
        filas.append((kw, m))
        print(f"solidez>={sol:.2f} contacto<={con:.2f} circ>={cir:.2f} | ajuste Dice {m['dice']:.3f} "
              f"P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} |dn| {m['dn']:.2f} sesgo {m['sesgo']:+.2f}",
              flush=True)
    base = [f for f in filas if f[0] == dict(solidez_min=0.85, contacto_max=0.25, circ_min=0.50)][0]
    mejor = max(filas, key=lambda f: f[1]["F1"] + f[1]["dice"])
    print("\nActual :", {k: round(v, 3) for k, v in base[1].items()})
    print("Mejor  :", mejor[0], {k: round(v, 3) for k, v in mejor[1].items()}, "(en ajuste)")
    print("\nConfirmación en 'reporte' (no se usó para elegir):")
    for nom, kw in (("actual", base[0]), ("mejor", mejor[0])):
        m = evaluar(rp, **kw)
        print(f"  {nom:6s} {kw} Dice {m['dice']:.3f} P {m['P']:.3f} R {m['R']:.3f} F1 {m['F1']:.3f} "
              f"|dn| {m['dn']:.2f} sesgo {m['sesgo']:+.2f}")


def resumen():
    """Tabla antes/después sobre las 46 imágenes anotadas: original, contraste_min=25 y v2."""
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
