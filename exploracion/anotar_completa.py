"""Anotación de folículos sobre la IMAGEN COMPLETA (no solo el cuadrado de 128 px), Dataverse.

Reutiliza la herramienta del TP (mismos controles y criterio). Reparte las imágenes entre
las 3 personas para que nadie dibuje la misma. Guarda en mascaras_dv_completa_pN/ y .csv
(zlado = 256 = toda la imagen, así `comparar` evalúa sobre todo el ovario sin cambios).

  --modo mismas : las 20 imágenes de mascaras_dv.csv (permite comparar cuadrado vs imagen completa)
  --modo nuevas : las demás imágenes de Dataverse con split=cv (más potencia para decidir)

Ejemplos (desde la raíz del repo; reemplazar 1 por 2 o 3 según quién sea):
  python exploracion/anotar_completa.py --persona 1 --modo mismas
  python exploracion/anotar_completa.py --persona 1 --modo nuevas
Después de anotar, unir los 3 CSV:  python exploracion/anotar_completa.py --unir
"""
import argparse
import csv
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "procesamiento"))
import segmentacion as seg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--persona", type=int, choices=[1, 2, 3])
ap.add_argument("--modo", choices=["mismas", "nuevas"], default="mismas")
ap.add_argument("--unir", action="store_true")
a, resto = ap.parse_known_args()
ROOT = seg.ROOT

if a.unir:
    filas = []
    for p in (1, 2, 3):
        f = ROOT / f"mascaras_dv_completa_p{p}.csv"
        if f.exists():
            filas += list(csv.DictReader(open(f, encoding="utf-8")))
    with open(ROOT / "mascaras_dv_completa.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, seg.CAMPOS)
        w.writeheader(); w.writerows({k: r[k] for k in seg.CAMPOS} for r in filas)
    print(f"{len(filas)} imágenes -> mascaras_dv_completa.csv")
    raise SystemExit

if not a.persona:
    raise SystemExit("Falta --persona 1, 2 o 3")

previas = {r["imagen"] for r in csv.DictReader(open(ROOT / "mascaras_dv.csv", encoding="utf-8"))}
_orig = seg.armar_muestra


def _muestra(n, rng, splits, fuente, solo_cv=True):
    m, origen = _orig(1000, rng, splits, "dv", solo_cv=(a.modo == "nuevas"))
    rel = lambda p: p.relative_to(ROOT).as_posix()
    m = [(p, cl) for p, cl in m if (rel(p) in previas) == (a.modo == "mismas")]
    m = sorted(m)[a.persona - 1::3]
    return m, f"{origen} | modo {a.modo} | persona {a.persona}"


seg.armar_muestra = _muestra
seg.cmd_anotar_mascaras((["--incluir-holdout"] if a.modo == "mismas" else []) + ["--zona", "256", "--fuente", "dv", "--sufijo", f"_dv_completa_p{a.persona}",
                         "--n-por-clase", "1000"] + resto)
