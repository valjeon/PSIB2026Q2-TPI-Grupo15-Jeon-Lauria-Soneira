# PSIB - Grupo 15: Detección de SOP en ecografías
Trabajo final de Procesamiento de Señales e Imágenes Biomédicas (ITBA). Pipeline que acondiciona ecografías ováricas, detecta y cuenta folículos, extrae características de los folículos y del estroma, y clasifica cada ecografía como compatible o no con síndrome de ovario poliquístico (SOP). Se entrena con Dataverse y se valida externamente en Kaggle, evaluando siempre por ecografía y no por imagen, para no inflar los resultados con variantes de una misma paciente.

## Datasets
| Dataset | Uso | Contenido |
|---|---|---|
| [Polycystic Ovary Ultrasound Images Dataset](https://doi.org/10.34820/FK2/QVCP6V) (Telkom University, Dataverse) | Entrenamiento y validación interna | 54 imágenes, una por ecografía (52 usadas, ver `splits2.csv`) |
| [PCOS detection using ultrasound images](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images) (Kaggle) | Solo validación externa | Unas 3850 imágenes que provienen de 8 ecografías |

Las imágenes de Kaggle ya están en `data/raw/`. Las de Dataverse no están en el repo: hay que descargarlas (ver Instalación).

## Instalación
```
python3 -m venv venv                # en Windows: python -m venv venv
source venv/bin/activate            # en Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Descarga de Dataverse a `data/dv_raw/` (carpeta ignorada por git):
```
mkdir -p data/dv_raw
curl -L -o data/dv_raw/dv.zip "https://dataverse.telkomuniversity.ac.id/api/access/dataset/:persistentId/?persistentId=doi:10.34820/FK2/QVCP6V"
unzip data/dv_raw/dv.zip -d data/dv_raw
```
Si el comando falla, se puede bajar el ZIP desde la página del dataset (Access Dataset → Download ZIP) y descomprimirlo en `data/dv_raw/`.

## Estructura
```
data/raw/                    imágenes de Kaggle (en el repo)
data/dv_raw/                 imágenes de Dataverse descargadas (no se suben)
data/all/                    las dos bases unificadas y divididas en clases (se genera con limpieza.py unir)
data/clean/                  imágenes sin ilegibles, vacías ni duplicados (se genera con limpieza.py limpiar)
procesamiento/               los 4 módulos del pipeline
exploracion/                 filtros y segmentadores adicionales, anotación sobre imagen completa y clasificación
reports/                     tablas, resúmenes y figuras generados

Archivos generados o anotados:
rois.csv                     bloques homogéneos de 16×16 px marcados a mano (para el ENL)
mascaras.csv, mascaras/      folículos dibujados a mano en un recuadro de 128 px (Kaggle)
mascaras_dv.csv, mascaras_dv/                folículos dibujados a mano en un recuadro de 128 px (Dataverse)
mascaras_dv_completa_pN.csv, ..._pN/         folículos dibujados sobre la imagen completa por cada anotadora (N = 1, 2, 3)
mascaras_dv_completa.csv                     unión de las tres anotadoras (46 imágenes de Dataverse)
splits.csv, splits2.csv      grupos de imágenes de una misma ecografía y particiones
excluidas.csv                imágenes excluidas y el motivo
```

## Código

### `procesamiento/`
Cada archivo tiene comandos (`python procesamiento/<archivo>.py <comando> -h`):

| Archivo | Utilidad | Comandos |
|---|---|---|
| `limpieza.py` | Unifica los datasets, elimina imágenes ilegibles, vacías y duplicadas, audita sesgos de adquisición (tamaño, brillo, marcas) y agrupa las imágenes de una misma ecografía | `unir`, `limpiar`, `auditar`, `splits`, `duplicados` |
| `preprocesamiento.py` | Quita marcas, recorta el área útil, lleva a 256 × 256 px y compara filtros de speckle con el ENL y el índice β | `comparar`, `anotar-rois`, `elegir-filtro`, `procesar` |
| `segmentacion.py` | Delimita el abanico ecográfico, umbrala los folículos y evalúa las combinaciones de método, filtro y contraste contra las máscaras manuales (Dice, detección por folículo, error del conteo) | `comparar`, `ver-casos`, `anotar-mascaras` |
| `texturas.py` | Calcula las características de folículos y estroma y las compara entre clases por fuente (AUC y test de permutaciones) | (sin comandos) |

### `exploracion/`
| Archivo | Utilidad |
|---|---|
| `filtros_extra.py` | Filtros anti-speckle adicionales (Lee, Kuan, bilateral, NLM, variación total, Perona-Malik, SRAD, wavelet, guiado, ASF, log-Wiener) y CLAHE |
| `segmentadores_extra.py` | Segmentadores adicionales (top-hat, Sauvola, Niblack, blobs LoG/DoG/DoH, isodata, Li, triangle, k-means, GMM, MSER, random walker, SLIC, watershed por gradiente) |
| `ensamble.py` | Corre la comparación de `segmentacion.py` con los filtros y segmentadores extra, y la votación entre segmentadores (`voto3`, `voto5`) |
| `anotar_completa.py` | Anotación de folículos sobre la imagen completa, repartida entre las 3 anotadoras, y unión de las anotaciones |
| `clasificar.py` | Clasificación por ecografía: random forest balanceado, MLP y regresión logística de referencia, con validación interna (leave-one-out en Dataverse) y externa (Kaggle) |
| `figuras_mejoras.py` | Figuras del pipeline paso a paso sobre ecografías concretas: preprocesamiento, multi-Otsu, pasos de la segmentación, criterios de rechazo, regiones de las características y detección contra la máscara manual |


## Orden en que se corren
Todos los comandos se corren desde la raíz del repositorio y en este orden.
```
# 1. Limpieza
python procesamiento/limpieza.py unir --extra data/dv_raw --fuente dv
python procesamiento/limpieza.py limpiar
python procesamiento/limpieza.py auditar
python procesamiento/limpieza.py splits                 # no hace falta: splits.csv ya está en el repo
python procesamiento/limpieza.py duplicados             # no hace falta: genera splits2.csv, que ya está en el repo

# 2. Preprocesamiento y elección del filtro
python procesamiento/preprocesamiento.py comparar
python procesamiento/preprocesamiento.py elegir-filtro  # usa rois.csv
python procesamiento/preprocesamiento.py procesar

# 3. Segmentación (compara contra las máscaras manuales)
python procesamiento/segmentacion.py comparar --mascaras mascaras.csv --splits splits2.csv --conjunto ajuste
python procesamiento/segmentacion.py comparar --mascaras mascaras.csv --splits splits2.csv --conjunto reporte \
    --metodos multiotsu --filtros wiener3 --contrastes ninguno
# sobre la imagen completa de Dataverse (46 imágenes anotadas)
python procesamiento/segmentacion.py comparar --mascaras mascaras_dv_completa.csv --splits splits2.csv --conjunto todos \
    --metodos multiotsu --filtros wiener3 --contrastes ninguno

# 4. Características y comparación entre clases
python procesamiento/texturas.py

# 5. Clasificación (Dataverse para entrenar, Kaggle para validar)
python exploracion/clasificar.py
```

`splits.csv` y `splits2.csv` ya están en el repo y no conviene regenerarlos: `splits` y `duplicados` vuelven a numerar los grupos, y las anotaciones y las características dependen de esa numeración.

`unir` sin `--extra` usa solo el dataset de Kaggle de `data/raw/`. Si se agrega otro dataset, sus archivos se copian a `data/all/<clase>/<fuente>_<nombre>`.

### Exploración de filtros y segmentadores
```
python exploracion/ensamble.py comparar --mascaras mascaras.csv --conjunto ajuste \
    --metodos multiotsu voto3 voto5 --filtros wiener3 --contrastes ninguno
```
Los resultados se escriben en `exploracion/reports/`.

### Anotaciones manuales
Las anotaciones ya están en el repo. Para rehacerlas:
```
python procesamiento/preprocesamiento.py anotar-rois     # bloques homogéneos (para el ENL)
python procesamiento/segmentacion.py anotar-mascaras     # contornos de folículos en un recuadro de 128 px

# sobre la imagen completa, repartida entre 3 personas (N = 1, 2 o 3)
python exploracion/anotar_completa.py --persona N --modo mismas
python exploracion/anotar_completa.py --persona N --modo nuevas
python exploracion/anotar_completa.py --unir             # junta las tres en mascaras_dv_completa.csv
```
Controles de la herramienta: clic = vértice, clic derecho = cierra el folículo, `u` deshace, ENTER guarda, `z` = sin folículos, `s` saltea, `q` sale (lo guardado se conserva y se puede retomar).

## Resultados
Los resultados se escriben en `reports/`. Los principales:

| Archivo | Contenido |
|---|---|
| `resumen_limpieza.txt`, `resumen_auditoria.txt` | Limpieza, sesgos de adquisición y grupos de ecografías |
| `enl_resumen_manual.txt` | Ranking de filtros por ENL y β |
| `resumen_dice_*.txt`, `seg_finalistas_*.csv` | Evaluación de la segmentación y combinaciones finalistas |
| `caracteristicas_comparacion.csv`, `caracteristicas_resumen.txt` | AUC, p de permutación y sentido de cada característica por fuente |
| `clasificacion_resultados.csv` | Métricas de cada modelo (AUC, sensibilidad, especificidad, exactitud) con IC 95 %, en validación interna y externa |
| `clasificacion_predicciones.csv` | Probabilidad de SOP que da cada modelo a cada ecografía |