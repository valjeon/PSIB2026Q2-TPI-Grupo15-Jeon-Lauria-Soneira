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
procesamiento/               los 5 módulos del pipeline
exploracion/                 alternativas evaluadas, anotación sobre imagen completa, clasificación y selección de características
reports/                     tablas, resúmenes y figuras generados
```

### Archivos de la raíz
Se dejan en la raíz porque los scripts los buscan ahí.

**Anotaciones manuales**

| Archivo / carpeta | Contenido |
|---|---|
| `rois.csv` | Bloques homogéneos de 16×16 px marcados a mano (para el ENL) |
| `mascaras.csv`, `mascaras/` | Folículos dibujados en un recuadro de 128 px (Kaggle) |
| `mascaras_dv.csv`, `mascaras_dv/` | Folículos dibujados en un recuadro de 128 px (Dataverse) |
| `mascaras_dv_completa_pN.csv`, `mascaras_dv_completa_pN/` | Folículos dibujados sobre la imagen completa por cada anotadora (N = 1, 2, 3) |
| `mascaras_dv_completa.csv` | Unión de las tres anotadoras (46 imágenes de Dataverse); es la referencia de la evaluación de la segmentación |

**Particiones y exclusiones**

| Archivo | Contenido |
|---|---|
| `splits.csv`, `splits2.csv` | Grupos de imágenes de una misma ecografía y particiones |
| `excluidas.csv` (en `reports/`) | Imágenes excluidas y el motivo |

## Código

### `procesamiento/`
Cada archivo tiene comandos (`python procesamiento/<archivo>.py <comando> -h`):

| Archivo | Utilidad | Comandos |
|---|---|---|
| `limpieza.py` | Unifica los datasets, elimina imágenes ilegibles, vacías y duplicadas, audita sesgos de adquisición (tamaño, brillo, marcas) y agrupa las imágenes de una misma ecografía | `unir`, `limpiar`, `auditar`, `splits`, `duplicados` |
| `preprocesamiento.py` | Quita marcas, recorta el área útil, lleva a 256 × 256 px y compara filtros de speckle con el ENL y el índice β | `comparar`, `anotar-rois`, `elegir-filtro`, `procesar` |
| `segmentacion.py` | Delimita el abanico ecográfico, umbrala los folículos y evalúa las combinaciones de método, filtro y contraste contra las máscaras manuales (Dice, detección por folículo, error del conteo) | `comparar`, `ver-casos`, `anotar-mascaras` |
| `texturas.py` | Calcula las características de folículos y estroma y las compara entre clases por fuente (AUC y test de permutaciones). Con `--wavelet` suma 20 características de la transformada wavelet | (sin comandos) |
| `figuras.py` | Figuras del informe a partir de los resultados de `reports/` | (sin comandos) |

### `exploracion/`
| Archivo | Utilidad |
|---|---|
| `filtros_extra.py` | Filtros anti-speckle adicionales (Lee, Kuan, bilateral, NLM, variación total, Perona-Malik, SRAD, wavelet, guiado, ASF, log-Wiener) y CLAHE |
| `segmentadores_extra.py` | Segmentadores adicionales (top-hat, Sauvola, Niblack, blobs LoG/DoG/DoH, isodata, Li, triangle, k-means, GMM, MSER, random walker, SLIC, watershed por gradiente) |
| `ensamble.py` | Corre la comparación de `segmentacion.py` con los filtros y segmentadores extra, y la votación entre segmentadores (`voto3`, `voto5`) |
| `anotar_completa.py` | Anotación de folículos sobre la imagen completa, repartida entre las 3 anotadoras, y unión de las anotaciones |
| `recall_segmentacion.py` | Diagnóstico de los folículos manuales que la segmentación no detecta (filtrados, poco oscuros o de forma) y barrido de los umbrales de los filtros de candidatos |
| `clasificar.py` | Clasificación por ecografía: random forest balanceado, MLP y regresión logística de referencia, con validación interna (leave-one-out en Dataverse) y externa (Kaggle). Con `--extendido` suma las variantes con wavelet y el control de adquisición |
| `redundancia.py` | Agrupa las características muy correlacionadas (Spearman) y deja una por grupo, sin mirar la clase |
| `seleccion_k.py` | Elige cuántas características usar por modelo (k) y compara los modelos con validación interna y un conjunto de prueba de 6 ecografías |
| `aumentar_k.py` | Efecto del data augmentation sobre el pipeline de `seleccion_k.py` (dentro de cada partición y antes de separar). Con `--generar` regenera las variantes (necesita `data/clean/`) |
| `sensibilidad_arboles.py` | AUC interno del random forest con 100, 300, 500 y 1000 árboles y varias semillas, con 30 características y con la versión reducida (justifica los 300 árboles) |
| `sensibilidad_neuronas.py` | AUC interno del MLP con 2, 4, 8, 16 y 32 neuronas en la capa oculta y varias semillas; por defecto con las 44 ecografías de `seleccion_k.py` (`--sin-prueba` usa las 50) |
| `figura_filtros_segmentacion.py` | Figura que compara la segmentación de una misma ecografía con distintos filtros (necesita `data/clean/`) |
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
python procesamiento/texturas.py --wavelet               # --wavelet suma las 20 características wavelet

# 5. Clasificación (Dataverse para entrenar, Kaggle para validar)
python exploracion/clasificar.py
python exploracion/clasificar.py --extendido             # + variantes con wavelet y control de adquisición

# 6. Reducción de características y selección de k (solo Dataverse)
python exploracion/redundancia.py
python exploracion/seleccion_k.py
python exploracion/redundancia.py --wavelet --salida reports/wavelet
python exploracion/seleccion_k.py --redundancia reports/wavelet/redundancia_grupos.csv --salida reports/wavelet_holdout

# 7. Data augmentation (usa las variantes de exploracion/reports/caracteristicas_aumentadas.csv)
python exploracion/aumentar_k.py

# 8. Sensibilidad a los hiperparámetros fijados de antemano (solo Dataverse)
python exploracion/sensibilidad_arboles.py --semillas 0 1 2     # el informe usa 3 semillas
python exploracion/sensibilidad_neuronas.py                     # 5 semillas, 44 ecografías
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
Cada imagen la anotó una sola persona. La columna `conjunto` (`ajuste` o `reporte`) se asignó alternando por clase dentro de cada tanda de anotación, lo que dejó 27 imágenes de ajuste y 19 de reporte (con solo 4 con SOP en reporte). Las 6 imágenes de Dataverse sin anotar son del hold-out de `splits.csv` y son todas sanas.

Controles de la herramienta: clic = vértice, clic derecho = cierra el folículo, `u` deshace, ENTER guarda, `z` = sin folículos, `s` saltea, `q` sale (lo guardado se conserva y se puede retomar).

## Resultados
Los resultados se escriben en `reports/`. Los principales:

| Archivo | Contenido |
|---|---|
| `resumen_limpieza.txt`, `resumen_auditoria.txt` | Limpieza, sesgos de adquisición y grupos de ecografías |
| `enl_resumen_manual.txt` | Ranking de filtros por ENL y β |
| `resumen_dice_dv_completa46*.txt`, `seg_dice_dv_completa46*.csv`, `seg_finalistas_dv_completa46*.csv` | Evaluación de la segmentación sobre las 46 imágenes completas de Dataverse (sin sufijo: umbrales originales de los filtros de candidatos; `_v2`: umbrales relajados, los del pipeline final) |
| `caracteristicas_comparacion.csv`, `caracteristicas_resumen.txt` | AUC, p de permutación y sentido de cada característica por fuente |
| `clasificacion_resultados.csv` | Métricas de cada modelo (AUC, sensibilidad, especificidad, exactitud) con IC 95 %, en validación interna y externa |
| `clasificacion_predicciones.csv` | Probabilidad de SOP que da cada modelo a cada ecografía |
| `redundancia_*.csv` | Grupos de características correlacionadas y cuáles se conservan (con wavelet: `wavelet/`) |
| `seleccion_f.csv`, `seleccion_k_*.csv` | Puntaje F de cada característica, k elegido por modelo, AUC, sensibilidad y especificidad con IC 95 % y diferencias pareadas entre modelos (con 6 ecografías de prueba: `holdout/`; con wavelet: `wavelet_holdout/`) |
| `augmentation_k_*.csv` | Efecto del data augmentation por ecografía y por fila |
| `sensibilidad_arboles.csv`, `sensibilidad_neuronas.csv` | AUC interno por cantidad de árboles o de neuronas y semilla (`sensibilidad_neuronas_50.csv`: con las 50 ecografías) |

`ensamble.py`, `aumentar_k.py --generar` y `figura_filtros_segmentacion.py` escriben en `exploracion/reports/`.

### Alternativas evaluadas
| Qué se probó | Script | Resultados |
|---|---|---|
| Filtros de speckle y segmentadores alternativos | `filtros_extra.py`, `segmentadores_extra.py`, `ensamble.py` | `exploracion/reports/dv_filtros_x_segmentadores_*.txt` |
| Ajuste de los umbrales de los filtros de candidatos | `recall_segmentacion.py` | `reports/*_completa46*` |
| Características wavelet | `texturas.py --wavelet`, `clasificar.py --extendido` | `reports/caracteristicas_*`, `reports/clasificacion_*` |
| Reducción de características por redundancia y selección de k | `redundancia.py`, `seleccion_k.py` | `reports/seleccion_*`, `reports/holdout/`, `reports/wavelet_holdout/` |
| Sensibilidad del random forest (árboles) y del MLP (neuronas) | `sensibilidad_arboles.py`, `sensibilidad_neuronas.py` | `reports/sensibilidad_*.csv` |
| Data augmentation | `aumentar_k.py` | `reports/augmentation_k_*.csv` |