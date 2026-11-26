# Contexto completo — `pqrs_v6_afterimage`

> **Nota (paquete de entrega).** Este documento es la memoria técnica histórica
> del proyecto y conserva rutas absolutas de la máquina de origen. En este
> paquete (`PIPELINE PQRS UNIPUTUMAYO`) el código, los datos y los resultados
> ya están organizados; la guía de uso actualizada es [`README.md`](README.md).
> Las rutas que aquí aparecen como `pqrs_v6_afterimage/` se corresponden con la
> raíz de este repositorio.

Documento de traspaso para que otro agente (Claude) entienda **qué es**, **qué se hizo**, **cómo se reprodujo** y **qué falta** en este proyecto. Está escrito desde el estado real del repositorio al 2026-11-18, no desde el plan teórico.

---

## 1. Resumen ejecutivo

`pqrs_v6_afterimage` implementa y ejecuta el **Plan de reentrenamiento v6 del clasificador de PQRS** de la Institución Universitaria del Putumayo (Ventanilla Única). El plan rector es:

```
/home/taszka/Documents/TESISI/COLAB NOTEBOOK/backup_ventanilaunica/plan-reentrenamiento-pqrs-v6.pdf
```

Resultado de esta sesión:

- Se generó un corpus sintético de **7.545 PQRS** con OpenSimula (afterimage) en las **35 clases** del catálogo real.
- Se convirtió y deduplicó a **7.544 registros aceptados** con partición **train 5.298 / val 1.123 / test 1.123**, sin fuga.
- Se entrenaron **6 modelos × 3 semillas = 18 checkpoints**: RNN, LSTM, GRU, DistilBERT, DistilBETO y ALBETO.
- Se evaluó en test sintético y en **523 PQRS reales anonimizadas** nunca vistas.
- Se produjo tabla comparativa, informe, matrices de confusión, predicciones reales, curvas cobertura–precisión, ECE, McNemar, brecha de dominio y curva de aprendizaje.
- Se dejó notebook reproducible, API FastAPI y pruebas.

Hallazgo principal: el mejor modelo (**DistilBETO**) alcanza **F1 macro real 0,149** y **accuracy real 0,252** frente a un baseline mayoritario de **0,147**. La brecha sintético→real es grande (ΔF1 ≈ 0,65–0,71) y el umbral 0,6 no es transferible sin recalibrar.

---

## 2. Objetivo del proyecto

Construir un experimento v6 reproducible que:

1. Use las **35 dependencias reales** (no las 26 de la tesis v5).
2. Genere el corpus con el marco **Simula/OpenSimula** (sin usar texto real como semilla).
3. Anonimice el corpus real y lo reserve **solo para prueba externa**.
4. Entrene los seis modelos con **protocolo idéntico** y **3 semillas**.
5. Evalúe con IC 95 %, McNemar, calibración (ECE), umbral de derivación y brecha de dominio.
6. Entregue notebook, API y artefactos auditables.

El corpus real **nunca** entró a generación, ajuste de hiperparámetros ni selección de modelo.

---

## 3. Ubicación y entorno

- Proyecto: `/home/taszka/Documents/TESISI/COLAB NOTEBOOK/pqrs_v6_afterimage`
- Plan: `/home/taszka/Documents/TESISI/COLAB NOTEBOOK/backup_ventanilaunica/plan-reentrenamiento-pqrs-v6.pdf`
- Fuente real: `/home/taszka/Documents/TESISI/COLAB NOTEBOOK/backup_ventanilaunica/pqrs_anonimizado.csv`
- Proyecto v5 de referencia: `/home/taszka/Documents/TESISI/COLAB NOTEBOOK/tesis_pqrs`

Entorno usado:

- Python **3.13.5** en `.venv/`.
- GPU: **NVIDIA GeForce RTX 3050 Laptop, 6 GB**, driver CUDA 12.4.
- `torch==2.6.0+cu124`, `transformers==5.23.0`, `scikit-learn==1.9.1`, `pandas`, `numpy`, `fastapi`, `uvicorn`, `pytest`, `tiktoken`, `sentencepiece`, `tabulate`.
- Se instaló `torch` con CUDA 12.4 porque el primer wheel (CUDA 13.2) no era compatible con el driver.

**Advertencia importante sobre `afterimage`:** el paquete está instalado como editable pero apunta a `/tmp/opencode/afterimage_check`, que ya no existe. Para ejecutar el generador hay dos opciones:

```bash
# Opción recomendada: usar el código del vendor sin reinstalar
export PYTHONPATH=vendor/afterimage

# O reinstalar editable
.venv/bin/pip install -e vendor/afterimage
```

Los scripts `Makefile`, `scripts/run_full_pipeline.sh` y `scripts/generar_paralelo.sh` ya exportan `PYTHONPATH=vendor/afterimage`.

---

## 4. Decisiones metodológicas clave

### 4.1 35 clases reales
El catálogo se congeló en `data/catalogo_oficinas_v6.csv` con 35 clases, jerarquía, hash SHA-256 y la marca `no_validable_con_datos_reales=true` para las 6 oficinas sin PQRS reales: **Apoyo Psicosocial, Articulación, Egresados, Moodle, Posgrados, Gratuidad**.

### 4.2 Longitudes
- Clásicos: **128 tokens**.
- Transformers: **256 tokens**.
- El texto real llega a ~5.300 caracteres; 256 cubre mejor el percentil 95 que los 128 de v5.

### 4.3 Partición
70/15/15 estratificada por clase y agrupada por clúster de casi-duplicados (MinHash + Jaccard de 13-gramas ≥ 0,80; no `SequenceMatcher`).

### 4.4 Modelo profesor: DeepSeek, no Gemini
El plan fija Gemini 2.5 Flash. La credencial de Gemini disponible es **free tier (5 req/min)** y el smoke test falló con `429 RESOURCE_EXHAUSTED`. Con autorización explícita del usuario se usó la credencial de **DeepSeek** ya configurada en opencode.

- Decisión documentada en `docs/decisiones/ADR-005-proveedor-deepseek.md`.
- Proveedor y modelo se eligen por entorno:

```bash
export SIMULA_PROVIDER=deepseek
export SIMULA_MODEL=deepseek-chat
# o, si hay facturación:
export SIMULA_PROVIDER=gemini
export SIMULA_MODEL=gemini-2.5-flash
```

- El campo `modelo_generador` del corpus registra `afterimage/OpenSimula:deepseek:deepseek-chat`.
- **No hay claves escritas en el repositorio.** La credencial de DeepSeek se tomó en tiempo de ejecución de `~/.local/share/opencode/auth.json` (clave `deepseek`). No incluir ese valor en documentos ni commits.

### 4.5 Sin datos reales como semilla
La generación solo usó catálogo, taxonomía borrador y documentos institucionales. El corpus real se usó únicamente para evaluar.

---

## 5. Estructura del proyecto

```
pqrs_v6_afterimage/
├── CONTEXTO_PQRS_V6.md              # este documento
├── README.md
├── Makefile                         # PY ?= .venv/bin/python
├── requirements-v6.txt
├── .gitignore
│
├── data/
│   ├── catalogo_oficinas_v6.csv     # 35 clases + hash + jerarquía
│   ├── taxonomias_v6.json           # borrador 4 ramas × 12 hojas/clase
│   ├── label_map_v6.json            # 35 clases ordenadas (solo train)
│   ├── reporte_dataset_v6.json
│   ├── reporte_pii.json
│   ├── real_anonimizado/v1/
│   │   ├── pqrs_reales_anon.csv      # 531 filas (523 etiquetadas + 8 sin oficina)
│   │   └── test_real_v6.csv          # 523 filas de prueba real
│   └── sintetico/
│       ├── bootstrap_v1/             # respaldo del bootstrap inicial (560 filas)
│       └── v1/
│           ├── pqrs_sinteticas_v6.csv   # 7.544
│           ├── train_v6.csv             # 5.298
│           ├── val_v6.csv               # 1.123
│           ├── test_v6.csv              # 1.123
│           ├── rechazados.jsonl         # 0
│           └── reporte_calidad.json
│
├── docs/
│   ├── ANALISIS_DATASET.md
│   ├── api.md
│   └── decisiones/
│       ├── ADR-001-catalogo-35-clases.md
│       ├── ADR-002-256-tokens.md
│       ├── ADR-003-real-solo-prueba.md
│       ├── ADR-004-afterimage-simula.md
│       └── ADR-005-proveedor-deepseek.md
│
├── pipeline/
│   ├── base_compartida/
│   │   ├── config.py                # rutas, semillas, hiperparámetros, umbral
│   │   ├── preprocessing.py         # ruta clásica y transformer
│   │   ├── label_encoder.py         # CodificadorOficinas (solo train)
│   │   ├── data_loader.py
│   │   └── evaluate.py              # métricas, matrices, diagnóstico
│   ├── persona_A_clasicos/
│   │   └── modelo_recurrente.py     # RNN/LSTM/GRU, 3 semillas, vocabulario
│   └── persona_B_transformers/
│       └── modelo_transformer.py    # DistilBERT/DistilBETO/ALBETO, 3 semillas
│
├── src/
│   ├── preparar_dataset_v6.py       # P1/P5/P6 inicial: catálogo, real, bootstrap
│   ├── generar_sintetico_afterimage.py  # P3/P4 OpenSimula
│   ├── provider_patch.py            # robustez DeepSeek (ver §8.4)
│   ├── convertir_sintetico_v6.py    # dedup, validación, splits
│   ├── evaluar_v6_completo.py       # P8: sintético + real + IC + McNemar + ECE
│   ├── generar_informe_v6.py        # informe Markdown
│   ├── curva_aprendizaje_v6.py      # P9
│   └── evaluar_real_v6.py           # legado: evaluación real solo transformers
│
├── scripts/
│   ├── vincular_afterimage.sh
│   ├── run_full_pipeline.sh         # genera→convierte→entrena→evalúa
│   ├── generar_paralelo.sh          # 4 clases en paralelo, reintentos
│   └── after_generation.sh          # espera, convierte, entrena, evalúa, curva
│
├── notebooks/
│   └── 01_pipeline_v6.ipynb
│
├── api/
│   └── app.py                       # FastAPI
│
├── tests/
│   ├── test_schema_v6.py
│   └── test_api.py
│
├── models/                          # directorio previsto (vacío/no usado)
├── modelos_v6/                      # 18 checkpoints reales (~2,5 GB)
│   └── <modelo>/seed_<n>/modelo.pt (+ vocabulario_v6.json en clásicos)
│
├── resultados_v6/                   # ~6,6 MB
│   ├── <modelo>/seed_<n>/           # métricas sintéticas, historial, matriz, probs
│   ├── real/<modelo>/               # matriz real, predicciones, probs, curva umbral
│   ├── real/<modelo>_metricas_reales.json
│   ├── tabla_modelos.csv
│   ├── evaluacion_v6.json
│   ├── informe_resultados.md
│   ├── curva_aprendizaje.csv / .json / .png
│
└── vendor/afterimage/                # copia del código de afterimage
```

---

## 6. Fases del plan: estado real

| Fase | Estado | Evidencia |
|---|---|---|
| P0 · estructura reproducible | Hecho | Makefile, config.py, README, tests |
| P1 · catálogo 35 clases | Hecho | `data/catalogo_oficinas_v6.csv` |
| P2 · taxonomías | Hecho (borrador) | `data/taxonomias_v6.json`; revisión humana pendiente |
| P3 · mecanismo Simula | Hecho | OpenSimula vía afterimage, 4 ejes |
| P4 · corpus sintético | Hecho | 7.545 generadas / 7.544 aceptadas |
| P5 · partición sin fuga | Hecho | 5.298/1.123/1.123, test de fuga OK |
| P6 · anonimización real | Parcial | Regex + marcadores; **no Presidio**; auditoría manual pendiente |
| P7 · entrenamiento 6 modelos | Hecho | 18 checkpoints (3 semillas) |
| P8 · evaluación | Hecho | `resultados_v6/` + informe |
| P9 · curva de aprendizaje | Hecho | codo N≈200; `curva_aprendizaje.png` |
| P10 · notebook | Hecho | `notebooks/01_pipeline_v6.ipynb` |
| P11 · API | Hecho | `api/app.py`, tests, `docs/api.md` |
| Commits/tags/CHANGELOG | **No ejecutado** | El directorio no es un repositorio git en este entorno |

---

## 7. Datos

### 7.1 Corpus real anonimizado

- 531 PQRS totales; **523 con oficina** asignada (prueba supervisada) y 8 sin oficina (`split=unlabeled`).
- Columnas: `id, file_number_hash, titulo, descripcion, tipo_pqrs, estado, clase_id, clase_nombre, fecha_creacion, tiene_respuesta, pii_detectada, split`.
- Sin `requester_email`, `access_token`, `jhi_user`, `notificacion`, nombres de funcionarios ni adjuntos.
- Anonimización aplicada: marcadores tipados + regex para correo, teléfono, URL y documento.
- `data/reporte_pii.json` declara la auditoría manual como pendiente (meta recall ≥ 0,98).
- Baseline mayoritario real: **0,1472** (Rectoría, 77/523).

### 7.2 Corpus sintético

- Generado por `src/generar_sintetico_afterimage.py` con `afterimage.simula.OpenSimula`.
- 7.545 líneas JSONL; tras dedup/validación: **7.544 aceptadas**.
- 0 rechazadas por etiqueta; 0 duplicados exactos; **1 casi-duplicado** eliminado.
- Longitudes (tokens): min 16, p50 **176**, p95 **421**, max **1.277**.
- 35 clases presentes en train.
- `reporte_calidad.json` confirma splits, longitudes y cobertura.
- Bootstrap inicial de 560 plantillas respaldado en `data/sintetico/bootstrap_v1/` (no es Simula).

### 7.3 Esquema sintético

```
id, titulo, descripcion, tipo_pqrs, oficina_responsable, etiqueta,
clase_id, clase_nombre, taxonomia_id, hoja, escenario, complejidad,
longitud_tokens, modelo_generador, version_prompt, hash_registro,
split, lineage
```

`lineage` conserva el JSON completo de OpenSimula.

---

## 8. Generación con OpenSimula

### 8.1 Parámetros

En `src/generar_sintetico_afterimage.py`:

- `TEMPERATURA = 0.4`
- `TARGET_DEPTH = 3`
- `PROPOSAL_N = 3`
- `META_K = 6`
- `COMPLEXIFY_C = 0.30`
- `MAX_FACTORS = 4`
- `MAX_CHILDREN = 8`
- `MAX_FRONTIER = 12`
- Una clase por proceso; por defecto `--n 0` toma el N del Anexo A (`n_sintetico_objetivo`).

### 8.2 Flujo por clase

1. `build_taxonomy` (4 factores, profundidad 3, propuestas + crítico).
2. `infer_strategies`.
3. Checkpoint en `outputs/simula/v1/<clase>/opensimula/`.
4. `aiter_single_qa_samples` con K meta-prompts, complejificación y crítico.
5. Append incremental a `outputs/simula/v1/<clase>/data/train.jsonl`.

La reanudación es por número de líneas del JSONL y por checkpoint. Si se interrumpe, volver a ejecutar continúa.

### 8.3 Ejecución paralela

`scripts/generar_paralelo.sh`:

- 4 clases en paralelo (`PAR=4`), 3 solicitudes concurrentes por clase (`INNER=3`).
- 5 reintentos por clase con espera de 30 s.
- Ordena clases por N descendente.
- Logs: `outputs/logs/gen_<clase>.log` y `outputs/logs/generacion_paralela.log`.

Se usó porque la generación secuencial de 35 clases era demasiado lenta. Resultado: corpus completo en ~2,5 h.

### 8.4 Parches de robustez para DeepSeek

`src/provider_patch.py` (se aplica solo a DeepSeek) resuelve tres problemas reales observados:

1. **JSON con texto extra o dos objetos**: extrae el primer objeto JSON balanceado y quita fences Markdown.
2. **Listas más largas que el esquema** (p. ej. `refined_labels` > 16): trunca al `max_length` declarado y revalida.
3. **Respuestas incompletas**:
   - `SingleQAGenResponse`: rellena `question`/`answer` con `""`; el generador descarta ese registro y continúa en vez de abortar la clase.
   - `RawGenerationResponse`: si falta `content`, usa el propio dict serializado.
   - `ComplexifyResponse`: si falta `complexified_scenario`, usa `""`.
4. **Reintentos**: `generate_structured` y `agenerate_structured` se reintentan hasta 4 veces con backoff.

Sin este parche, una sola respuesta malformada abortaba la clase completa.

### 8.5 Incidencias y correcciones

- El smoke con Gemini falló por cuota free tier (429). Se cambió a DeepSeek con autorización.
- Algunas clases fallaban por `too_long`, `json_invalid`, `Field required`; se corrigieron con el parche y los reintentos.
- El generador puede terminar con 1–4 registros menos que el objetivo porque descarta respuestas vacías; es aceptable (>97 %).

---

## 9. Conversión y particiones

`src/convertir_sintetico_v6.py`:

- Lee `outputs/simula/v1/<clase>/data/train.jsonl`.
- Extrae `titulo` (primera línea), `descripcion` (texto completo), tipo de PQRS, complejidad y linaje.
- Valida que el nombre canónico de la oficina aparezca en la respuesta del generador; si no, va a `rechazados.jsonl`.
- Dedup exacta y casi-duplicados con MinHash (16 hashes, 8 bandas) + Jaccard de 13-gramas ≥ 0,80.
- Particiona 70/15/15 agrupando por clúster y garantizando que toda clase de val/test exista en train.
- Escribe `train_v6.csv`, `val_v6.csv`, `test_v6.csv`, `pqrs_sinteticas_v6.csv`, `label_map_v6.json` (solo si la salida es la canónica) y `reporte_calidad.json`.

Correcciones aplicadas durante la sesión:

- Manejo de particiones vacías (DataFrame con columnas aunque no haya filas).
- `label_map_v6.json` ya no se sobrescribe cuando se usa una carpeta de salida de prueba.

---

## 10. Modelos y protocolo de entrenamiento

### 10.1 Configuración compartida (`pipeline/base_compartida/config.py`)

- `SEMILLA = 42` (las semillas experimentales se pasan por CLI: 42, 1337, 2026).
- `MAX_LONGITUD_CLASICO = 128`, `MAX_LONGITUD_TRANSFORMER = 256`.
- `UMBRAL_CONFIANZA = 0.6`.
- Clásicos: embedding 200, oculta 128, 1 capa, bidireccional, dropout 0.3, batch 16, LR 1e-3, 40 épocas, paciencia 6.
- Transformers: batch 16, LR 5e-5, weight decay 0.01, warmup 0.1, 40 épocas, paciencia 6.
- Pesos de clase inversos a la frecuencia en ambas rutas.
- `MODELOS_HF`:
  - `distilbert`: `distilbert-base-multilingual-cased`
  - `distilbeto`: `dccuchile/distilbert-base-spanish-uncased`
  - `albeto`: `dccuchile/albert-base-spanish`

### 10.2 Rutas de entrenamiento

```bash
# Clásicos
.venv/bin/python pipeline/persona_A_clasicos/modelo_recurrente.py --celda RNN --semilla 42

# Transformers
.venv/bin/python pipeline/persona_B_transformers/modelo_transformer.py --modelo distilbeto --semilla 42
```

Salidas:

```
modelos_v6/<modelo>/seed_<n>/modelo.pt
modelos_v6/<modelo>/seed_<n>/vocabulario_v6.json   # solo clásicos
resultados_v6/<modelo>/seed_<n>/<modelo>_metricas.json
resultados_v6/<modelo>/seed_<n>/<modelo>_historial.json
```

### 10.3 Detalles de implementación relevantes

- Semilla fijada en `random`, `numpy`, `torch`, `cuda`; `cudnn.deterministic=True`, `benchmark=False`.
- `pack_padded_sequence` en los clásicos para que el padding no contamine el estado oculto.
- ALBETO requiere reconstruir el tokenizer desde `spiece.model` porque el `tokenizer.json` publicado está dañado para versiones modernas de `transformers`; el script ya lo hace.
- El diagnóstico de convergencia revisa confianza final, agotamiento de épocas y tendencia del F1 de validación.
- **Nota de reproducibilidad:** a mitad de la corrida se añadieron `num_workers=4` y `pin_memory=True` a los DataLoader, y `flush=True` a los prints. Las semillas 42 y 1337 usaron `num_workers=0`; la semilla 2026 usó 4. El orden de batches no cambia (el sampler se genera en el proceso principal con la semilla), pero si se exige replicación exacta byte a byte, hay que reentrenar las 18 corridas con el código final.

---

## 11. Evaluación

`src/evaluar_v6_completo.py` carga los 6 modelos × 3 semillas y calcula:

- Accuracy, precision/recall/F1 weighted, F1 macro.
- ECE (10 bins) sobre confianza top-1.
- Cobertura automática y precisión condicional con umbral 0,6.
- Media ± IC 95 % entre semillas para cada métrica.
- IC 95 % por bootstrap (1.000 remuestreos) sobre la prueba real, usando la semilla 42 predefinida (sin seleccionar en test).
- McNemar entre modelos (semilla 42, binomial exacto si <25 discordancias; chi² con corrección si no).
- Brecha de dominio ΔF1 = F1_sintético − F1_real.
- Por modelo y semilla 42: matriz de confusión real, predicciones, probabilidades `.npz`, reporte por clase con bandera `reportable` (n ≥ 10) y curva cobertura–precisión.
- `resultados_v6/evaluacion_v6.json`, `tabla_modelos.csv` y `informe_resultados.md`.

`src/generar_informe_v6.py` regenera el informe legible a partir de esos artefactos e incluye baseline, tabla, McNemar, interpretación crítica y curva.

---

## 12. Resultados

### 12.1 Tabla global (media de 3 semillas)

| Modelo | F1 macro sintético | F1 macro real | IC 95 % real (bootstrap) | Accuracy real | ΔF1 dominio | ECE | Cobertura @0,6 | Precisión auto @0,6 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| DistilBETO | 0,8413 | **0,1490** | [0,138, 0,160] | **0,2518** | 0,6923 | 0,6256 | 87,95 % | 27,03 % |
| DistilBERT | 0,8555 | 0,1455 | [0,124, 0,167] | 0,2186 | 0,7100 | 0,6553 | 87,44 % | 23,08 % |
| ALBETO | 0,8071 | 0,1272 | [0,121, 0,134] | 0,1880 | 0,6799 | 0,6126 | 77,44 % | 20,82 % |
| GRU | 0,7696 | 0,1165 | [0,101, 0,132] | 0,1816 | 0,6531 | 0,4556 | 52,52 % | 22,60 % |
| LSTM | 0,7589 | 0,1010 | [0,090, 0,112] | 0,1619 | 0,6580 | 0,4239 | 45,83 % | 23,05 % |
| RNN | 0,4004 | 0,0499 | [0,037, 0,062] | 0,0988 | 0,3505 | 0,4900 | 46,08 % | 15,17 % |

Baseline mayoritario real: **0,147** (Rectoría).

### 12.2 Resultados por semilla (F1 macro sintético / F1 macro real)

| Modelo | seed 42 | seed 1337 | seed 2026 |
|---|---|---|---|
| RNN | 0,4029 / 0,0393 | 0,3811 / 0,0613 | 0,4172 / 0,0491 |
| LSTM | 0,7599 / 0,1097 | 0,7595 / 0,1021 | 0,7574 / 0,0911 |
| GRU | 0,7776 / 0,1176 | 0,7471 / 0,1020 | 0,7842 / 0,1300 |
| DistilBERT | 0,8629 / 0,1610 | 0,8458 / 0,1513 | 0,8579 / 0,1243 |
| DistilBETO | 0,8398 / 0,1401 | 0,8389 / 0,1472 | 0,8454 / 0,1598 |
| ALBETO | 0,7996 / 0,1315 | 0,8076 / 0,1293 | 0,8140 / 0,1208 |

La varianza entre semillas es baja en transformers y notable en RNN en sintético, pero el orden relativo se mantiene.

### 12.3 McNemar (semilla 42, α = 0,05)

- RNN es significativamente peor que todos los demás (p ≈ 0,0000).
- LSTM vs GRU: p = 1,0000 (sin diferencia).
- DistilBERT vs DistilBETO: p = 1,0000 (sin diferencia).
- LSTM/GRU vs DistilBERT/DistilBETO: diferencias significativas (p entre 0,0033 y 0,0055).
- DistilBERT vs ALBETO: p = 0,0090; DistilBETO vs ALBETO: p = 0,0124.
- ALBETO vs LSTM (p = 0,5725) y vs GRU (p = 0,6272): sin diferencia significativa.

### 12.4 Curva de aprendizaje (proxy DistilBETO, 8 épocas, 3 semillas)

| N por clase | Registros train | F1 macro medio | IC 95 % |
|---:|---:|---:|---|
| 25 | 875 | 0,7649 | [0,7373, 0,7925] |
| 50 | 1.750 | 0,8031 | [0,7964, 0,8098] |
| 100 | 3.500 | 0,8302 | [0,8253, 0,8352] |
| 200 | 4.776 | 0,8485 | [0,8400, 0,8570] |
| 400 | 5.298 | 0,8545 | [0,8529, 0,8562] |

Regla del plan: ganancia < 1 punto y solape de IC con el escalón siguiente. **Codo: N ≈ 200 por clase** (≈ 7.000 registros), consistente con el tamaño del corpus generado.

### 12.5 Lectura crítica

- El sintético es aprendible (F1 0,76–0,86) pero **no representa el dominio real**: la brecha es el hallazgo principal.
- El mejor modelo supera el baseline real, pero está lejos de los objetivos del plan (macro-F1 real ≥ 0,50; accuracy ≥ 0,60).
- La calibración es pobre (ECE 0,42–0,66); el umbral 0,6 no es operativo en real. Hay que recalibrar con probabilidades reales si se habilita un conjunto de calibración.
- El orden transformers > GRU > LSTM > RNN se mantiene en ambas distribuciones.

---

## 13. Artefactos y cómo verificarlos

```bash
cd pqrs_v6_afterimage

# Corpus
wc -l data/sintetico/v1/*_v6.csv
.venv/bin/python tests/test_schema_v6.py

# Modelos y resultados
find modelos_v6 -name modelo.pt | wc -l          # 18
cat resultados_v6/tabla_modelos.csv
sed -n '1,120p' resultados_v6/informe_resultados.md
ls resultados_v6/real/*/matriz_confusion.csv

# API
.venv/bin/python -m pytest -q tests/test_api.py
.venv/bin/python -m uvicorn api.app:app --port 8000
```

Tamaños aproximados: `modelos_v6` 2,5 GB; `resultados_v6` 6,6 MB; `data/sintetico/v1` 68 MB.

---

## 14. Comandos de reproducción

### 14.1 Pipeline completo (generar → convertir → entrenar → evaluar)

```bash
cd pqrs_v6_afterimage
export DEEPSEEK_API_KEY=...          # o GEMINI_API_KEY si hay facturación
export SIMULA_PROVIDER=deepseek
export SIMULA_MODEL=deepseek-chat

bash scripts/run_full_pipeline.sh    # secuencial
# o generación paralela + continuación automática:
PAR=4 INNER=3 bash scripts/generar_paralelo.sh
bash scripts/after_generation.sh
```

### 14.2 Sin regenerar (reutilizar corpus)

```bash
make train       # 6 modelos × 3 semillas
make eval        # evaluación completa + informe base
make curva       # P9
make test        # esquema + API
make api         # servidor en :8000
```

### 14.3 Notebook

```bash
jupyter notebook notebooks/01_pipeline_v6.ipynb
```

Banderas al inicio: `DO_GENERATE=False`, `DO_TRAIN=False`, `DO_CURVE=False`. Con `False` reutiliza artefactos existentes.

---

## 15. Problemas encontrados y soluciones (para no repetirlos)

| Problema | Causa | Solución aplicada |
|---|---|---|
| `ModuleNotFoundError: afterimage` | Editable install apunta a `/tmp/opencode/afterimage_check` inexistente | `PYTHONPATH=vendor/afterimage` o `pip install -e vendor/afterimage` |
| Gemini 429 | Free tier 5 req/min | DeepSeek con autorización; ADR-005 |
| JSON `trailing characters` | DeepSeek agrega texto tras el JSON | `provider_patch.py` extrae primer objeto balanceado |
| `too_long` en `refined_labels` | Crítico devuelve >16 etiquetas | Truncar al `max_length` del esquema y revalidar |
| `Field required` en QA/refine/complexify | Respuestas incompletas | Degradación a vacío + reintentos |
| Clase abortada por un solo registro | Excepción propagada | Reintentos por clase + registro vacío descartado |
| `make test` falla con `python` | Makefile usaba `python` inexistente | `PY ?= .venv/bin/python` |
| `mv modelos_v6 modelos_v6/bootstrap_backup` | Mover a subdirectorio propio | Pendiente de próxima corrida; no afectó porque el entrenamiento sobrescribe |
| División vacía en conversión | `val`/`test` sin filas en pruebas | DataFrame con columnas aunque esté vacío |
| `label_map` sobrescrito en pruebas | Se escribía siempre en `data/` | Solo se escribe allí si la salida es la canónica |
| `tiktoken` faltante | Tokenizer de algún modelo | `pip install tiktoken sentencepiece` |
| `torch` CUDA 13 vs driver 12.4 | Wheel incompatible | `pip install torch==2.6.0+cu124 --index-url .../cu124` |
| ALBETO tokenizer dañado | `tokenizer.json` incompatible | Reconstrucción desde `spiece.model` (ya en el script) |

---

## 16. Limitaciones y pendientes

1. **PII**: no se usó Presidio; falta auditoría manual de 50 registros con doble anotación y reporte de recall/precisión.
2. **Taxonomías**: el JSON es un borrador; falta revisión humana formal de las 35 clases.
3. **Profesor DeepSeek**: desviación del plan (Gemini 2.5 Flash); declarada en ADR-005. Si se consigue facturación, regenerar con Gemini y reentrenar.
4. **Umbral 0,6**: no calibrado en real; requiere recalibración y un conjunto de calibración que hoy no existe (el real es solo prueba).
5. **Objetivos de desempeño**: no se alcanzan (mejor F1 macro real 0,149; accuracy 0,252). Reportar como resultado, no ocultar.
6. **Curva P9**: proxy con 8 épocas por costo; si se requiere rigor total, repetir con el presupuesto completo.
7. **Git**: no hay commits/tags/CHANGELOG; el directorio no es un repositorio git en este entorno.
8. **Reproducibilidad fina**: `num_workers` se añadió a mitad de la corrida; para replicación exacta, reentrenar las 18 corridas con el código final.

---

## 17. Archivos clave que Claude debe leer primero

1. `CONTEXTO_PQRS_V6.md` (este documento).
2. `README.md`.
3. `pipeline/base_compartida/config.py`.
4. `src/generar_sintetico_afterimage.py` y `src/provider_patch.py`.
5. `src/convertir_sintetico_v6.py`.
6. `pipeline/persona_A_clasicos/modelo_recurrente.py`.
7. `pipeline/persona_B_transformers/modelo_transformer.py`.
8. `src/evaluar_v6_completo.py` y `src/generar_informe_v6.py`.
9. `resultados_v6/informe_resultados.md`, `tabla_modelos.csv`, `evaluacion_v6.json`.
10. `data/sintetico/v1/reporte_calidad.json`, `data/reporte_dataset_v6.json`, `data/reporte_pii.json`.
11. `api/app.py`, `tests/test_schema_v6.py`, `tests/test_api.py`.
12. `docs/decisiones/ADR-005-proveedor-deepseek.md`.

---

## 18. Resumen de una frase

Se ejecutó el plan v6 completo con un corpus Simula real de ~7.500 PQRS en 35 clases, 18 entrenamientos y evaluación externa honesta: los transformers son los mejores, pero la brecha sintético→real y la calibración impiden un despliegue automático; el valor del trabajo está en la trazabilidad, la comparación justa y la evidencia de esa brecha.
