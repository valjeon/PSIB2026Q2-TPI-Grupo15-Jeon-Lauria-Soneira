"""Anotación de folículos sobre la imagen completa.

Usa la herramienta de segmentacion.py.
Reparte las imágenes entre los 3 integrantes.
Guarda en mascaras_dv_completa_pN/ y su .csv.
  --modo mismas : las 20 imágenes de ya anotadas en el cuadrado (permite comparar cuadrado vs imagen completa)
  --modo nuevas : el resto de las imagenes de Dataverse

Uso (desde la raíz; N=1, 2 o 3):
  python exploracion/anotar_completa.py --persona N --modo mismas
  python exploracion/anotar_completa.py --persona N --modo nuevas
  python exploracion/anotar_completa.py --unir
El último comando junta los 3 CSV en mascaras_dv_completa.csv."""

import argparse
import csv
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "procesamiento"))  # para poder importar segmentacion.py
import segmentacion as seg

ap = argparse.ArgumentParser()
ap.add_argument("--persona", type=int, choices=[1, 2, 3])
ap.add_argument("--modo", choices=["mismas", "nuevas"], default="mismas")
ap.add_argument("--unir", action="store_true")
# los argumentos restantes se pasan a segmentacion.py
a, resto = ap.parse_known_args()
ROOT = seg.ROOT

# junta las anotaciones de los 3 integrantes en un solo CSV
if a.unir:
    filas = []
    for p in (1, 2, 3):
        f = ROOT / f"mascaras_dv_completa_p{p}.csv"
        if f.exists():  # si no se anotó se saltea
            filas += list(csv.DictReader(open(f, encoding="utf-8")))
    with open(ROOT / "mascaras_dv_completa.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, seg.CAMPOS)  # se toman las mismas columnas que mascaras.csv
        w.writeheader(); w.writerows({k: r[k] for k in seg.CAMPOS} for r in filas)
    print(f"{len(filas)} imágenes -> mascaras_dv_completa.csv")
    raise SystemExit

if not a.persona:
    raise SystemExit("Falta --persona 1, 2 o 3")

# imagenes ya anotadas en el cuadrado (modo 'mismas'), el resto son las nuevas (modo 'nuevas')
previas = {r["imagen"] for r in csv.DictReader(open(ROOT / "mascaras_dv.csv", encoding="utf-8"))}
_orig = seg.armar_muestra   # toma funcion de preprocesamiento.py


def _muestra(n, rng, splits, fuente, solo_cv=True):
    # toma las imágenes que le tocan a la persona
    m, origen = _orig(1000, rng, splits, "dv", solo_cv=(a.modo == "nuevas"))
    rel = lambda p: p.relative_to(ROOT).as_posix()
    m = [(p, cl) for p, cl in m if (rel(p) in previas) == (a.modo == "mismas")]
    m = sorted(m)[a.persona - 1::3]
    return m, f"{origen} | modo {a.modo} | persona {a.persona}"


seg.armar_muestra = _muestra
seg.cmd_anotar_mascaras((["--incluir-holdout"] if a.modo == "mismas" else []) + ["--zona", "256", "--fuente", "dv", "--sufijo", f"_dv_completa_p{a.persona}",
                         "--n-por-clase", "1000"] + resto)
