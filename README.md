# PIPELINE PQRS UNIPUTUMAYO

Clasificador de **PQRS** (Peticiones, Quejas, Reclamos y Sugerencias) de la
**Institución Universitaria del Putumayo — Ventanilla Única**.

Este paquete contiene **todo lo necesario para entender, reproducir y volver a
ejecutar** el plan de reentrenamiento **v6**: corpus real anonimizado, generación
de datos sintéticos con *afterimage/OpenSimula*, entrenamiento de 6 modelos × 3
semillas, evaluación externa sobre PQRS reales, evaluación corregida, experimento
complementario con PQRS reales en validación cruzada, API de inferencia, notebook,
pruebas y todos los artefactos de resultados.

> Documento de traspaso detallado: [`CONTEXTO_PQRS_V6.md`](CONTEXTO_PQRS_V6.md).
> Este README es la guía de uso; el contexto es la memoria técnica completa.

---

## 1. Resumen

| Elemento | Detalle |
|---|---|
| Problema | Enrutar automáticamente una PQRS a una de las **35 dependencias** reales |
| Datos de entrenamiento | Corpus **sintético** generado con OpenSimula (Simula) + DeepSeek `deepseek-chat` |
| Datos de prueba | **523 PQRS reales anonimizadas**, nunca vistas en generación/ajuste/selección |
| Modelos | RNN, LSTM, GRU, DistilBERT, DistilBETO, ALBETO × semillas 42 / 1337 / 2026 |
| Métrica principal | **macro-F1 sobre lo real** (29 clases con casos reales) |
| Entregables | Corpus, 18 checkpoints, tabla comparativa, informe, matrices, curvas, ECE, McNemar, brecha de dominio, API, notebook |

### Resultados principales

**A) Evaluación base v6** — `resultados_v6/` (F1 macro real sobre la *unión* de
clases verdaderas y predichas, criterio original):

| Modelo | F1 macro sintético | F1 macro real | Accuracy real |
|---|---:|---:|---:|
| DistilBETO | 0,8413 | 0,1490 | 0,2518 |
| DistilBERT | 0,8555 | 0,1455 | 0,2186 |
| ALBETO | 0,8071 | 0,1272 | 0,1880 |
| GRU | 0,7696 | 0,1165 | 0,1816 |
| LSTM | 0,7589 | 0,1010 | 0,1619 |
| RNN | 0,4004 | 0,0499 | 0,0988 |

**B) Evaluación corregida** — `resultados_v6_corregido/` (F1 macro sobre las **29
clases con casos reales**, igual para todos los modelos; IC con t de Student;
bootstrap de la media de las 3 semillas; McNemar con Holm):

| Modelo | F1 macro real (29) | IC 95 % entre semillas | Accuracy real |
|---|---:|---|---:|
| DistilBETO | **0,1712** | [0,148, 0,194] | **0,2518** |
| DistilBERT | 0,1649 | [0,130, 0,200] | 0,2186 |
| ALBETO | 0,1506 | [0,129, 0,172] | 0,1880 |
| GRU | 0,1366 | [0,096, 0,178] | 0,1816 |
| LSTM | 0,1186 | [0,083, 0,154] | 0,1619 |
| RNN | 0,0597 | [0,026, 0,093] | 0,0988 |

Línea base mayoritaria (Rectoría): **accuracy 0,1472 · F1 macro 0,0089**.

**C) Experimento complementario (DistilBETO + PQRS reales, 5-fold CV)** —
`resultados_v6_cv_real/`:

| Métrica | Solo sintético | Sintético + reales |
|---|---:|---:|
| Accuracy real | 0,2447 | **0,4704** |
| F1 macro real (29) | 0,1642 | **0,3290** |
| ECE (calibración) | — | 0,2143 → **0,0680** |
| Cobertura @ umbral 0,6 | — | 0,606 → 0,415 |
| Acierto sobre umbral | — | 0,568 → 0,650 |

McNemar frente al modelo solo sintético: **p ≈ 1·10⁻²⁰** (mejora significativa).

**Conclusión honesta:** el sintético es aprendible (macro-F1 0,76–0,86) pero no
representa el dominio real (brecha ΔF1 ≈ 0,63–0,69). Incluir PQRS reales en el
entrenamiento **duplica con creces** el desempeño real y mejora la calibración,
pero aún no alcanza los objetivos operativos del plan (macro-F1 ≥ 0,50). El valor
del trabajo está en la trazabilidad y en la medición explícita de la brecha.

---

## 2. Estructura del repositorio

```
PIPELINE PQRS UNIPUTUMAYO/
├── README.md                       # esta guía
├── CONTEXTO_PQRS_V6.md             # memoria técnica completa del proyecto
├── Makefile                        # tareas: datos, generar, train, eval, api, test
├── requirements.txt                # dependencias completas
├── requirements-v6.txt             # dependencias mínimas originales
├── .gitignore / .gitattributes     # exclusión de secretos y LFS
│
├── data/
│   ├── catalogo_oficinas_v6.csv    # 35 clases + hash + jerarquía
│   ├── taxonomias_v6.json          # borrador 4 ramas × 12 hojas/clase
│   ├── label_map_v6.json           # 35 clases ordenadas
│   ├── reporte_dataset_v6.json     # auditoría del corpus
│   ├── reporte_pii.json            # auditoría de privacidad
│   ├── crudo/
│   │   └── pqrs_anonimizado.csv    # fuente real anonimizada (entrada de make datos)
│   ├── real_anonimizado/v1/
│   │   ├── pqrs_reales_anon.csv    # 531 filas (523 etiquetadas + 8 sin oficina)
│   │   └── test_real_v6.csv        # 523 PQRS de prueba real
│   └── sintetico/
│       ├── bootstrap_v1/           # respaldo del bootstrap (no es Simula)
│       └── v1/
│           ├── pqrs_sinteticas_v6.csv  # 7.544 registros con linaje
│           ├── train_v6.csv / val_v6.csv / test_v6.csv
│           ├── rechazados.jsonl
│           └── reporte_calidad.json
│
├── pipeline/                       # código de modelos (compartido)
│   ├── base_compartida/{config,preprocessing,label_encoder,data_loader,evaluate}.py
│   ├── persona_A_clasicos/modelo_recurrente.py
│   └── persona_B_transformers/modelo_transformer.py
│
├── src/                            # scripts del experimento v6
│   ├── preparar_dataset_v6.py      # P1/P5/P6: catálogo, normalización, bootstrap
│   ├── generar_sintetico_afterimage.py  # P3/P4: OpenSimula por clase
│   ├── provider_patch.py           # robustez de respuestas del profesor (DeepSeek)
│   ├── convertir_sintetico_v6.py   # dedup + splits 70/15/15
│   ├── evaluar_v6_completo.py      # evaluación base (P8)
│   ├── evaluar_v6_corregido.py     # evaluación corregida (29 clases, Holm, t)
│   ├── experimento_cv_real.py      # CV 5-fold con PQRS reales
│   ├── generar_informe_v6.py       # informe Markdown
│   ├── curva_aprendizaje_v6.py     # P9: curva de aprendizaje
│   └── evaluar_real_v6.py          # legado: real solo transformers
│
├── scripts/                        # orquestación
│   ├── run_full_pipeline.sh        # generar → convertir → entrenar → evaluar
│   ├── generar_paralelo.sh         # generación en paralelo con reintentos
│   ├── after_generation.sh         # continuación tras generar
│   └── vincular_afterimage.sh      # clona/instala afterimage en vendor/
│
├── notebooks/01_pipeline_v6.ipynb  # pipeline reproducible de arriba abajo
├── api/app.py                      # FastAPI: /health /models /predict /metrics
├── tests/                          # test_schema_v6.py + test_api.py
│
├── vendor/afterimage/              # código de afterimage/OpenSimula (sin .git)
│
├── resultados_v6/                  # evaluación base (modelos × semillas + real)
├── resultados_v6_corregido/        # evaluación corregida
├── resultados_v6_cv_real/          # experimento complementario
│
├── docs/
│   ├── ANALISIS_DATASET.md
│   ├── api.md
│   ├── EVALUACION_CORREGIDA.md     # instrucciones de la reevaluación
│   ├── EXPERIMENTO_CV_REAL.md      # instrucciones del experimento con reales
│   ├── plan-reentrenamiento-pqrs-v6.pdf
│   └── decisiones/ADR-001..005.md  # decisiones metodológicas
│
├── tools/extraccion/               # pipeline previo: MongoDB → CSV → anonimización
│   ├── export_pqrs_csv.py
│   ├── anonymize_pqrs_csv.py
│   ├── connect.py
│   └── README.md
│
├── referencia/v5/                  # predecesor (tesis v5), solo trazabilidad
│
└── modelos_v6/                     # NO incluido (2,5 GB): se regenera con make train
```

---

## 3. Requisitos e instalación

- **Python 3.11+** (probado con 3.13).
- GPU opcional pero recomendada para entrenar (probado en RTX 3050 6 GB).
- Entorno de referencia: `torch==2.6.0+cu124`, `transformers==5.23.0`,
  `scikit-learn==1.9.1` (ver `requirements.txt`).

```bash
# 1) Entorno
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) afterimage (OpenSimula) — el código ya está en vendor/
export PYTHONPATH=vendor/afterimage
#    alternativa persistente:
pip install -e vendor/afterimage

# 3) Verificar
make test
```

Si usas GPU NVIDIA, instala `torch` con el wheel CUDA de tu driver, por ejemplo:

```bash
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

---

## 4. Inicio rápido (sin regenerar ni reentrenar)

El repositorio ya trae **datos procesados**, **resultados** y **código**. Para
inspeccionar o levantar la API solo hacen falta los modelos entrenados
(ver §5 si no los tienes).

```bash
# Pruebas de esquema del corpus + API
make test

# Ver resultados
cat resultados_v6/informe_resultados.md
cat resultados_v6_corregido/informe_resultados.md
cat resultados_v6/tabla_modelos.csv

# API (requiere modelos_v6/)
make api           # http://localhost:8000/docs
```

Notebook reproducible (banderas `DO_GENERATE/DO_TRAIN/DO_CURVE = False` reutilizan
lo existente):

```bash
jupyter notebook notebooks/01_pipeline_v6.ipynb
```

---

## 5. Modelos entrenados (no incluidos por tamaño)

`modelos_v6/` pesa ~2,5 GB (18 checkpoints `.pt`), por lo que **no** se versiona
en Git. Tienes tres opciones:

1. **Regenerarlos** con el corpus incluido:
   ```bash
   make train        # 6 modelos × 3 semillas
   ```
2. **Restaurarlos** desde un backup/release de Git LFS o almacenamiento externo
   (colócalos exactamente en `modelos_v6/<modelo>/seed_<n>/modelo.pt`).
3. **Publicarlos** en un *release* de GitHub o en DVC/Drive y documentar el enlace
   en este README.

El listado esperado es:

```
modelos_v6/{rnn,lstm,gru,distilbert,distilbeto,albeto}/seed_{42,1337,2026}/modelo.pt
modelos_v6/{rnn,lstm,gru}/seed_{42,1337,2026}/vocabulario_v6.json   # clásicos
```

---

## 6. Reproducción completa

### 6.1 Reconstruir el corpus desde la fuente

```bash
make datos          # lee data/crudo/pqrs_anonimizado.csv y regenera data/
make convertir      # (opcional) valida/deduplica el corpus sintético
```

`make datos` deja un *bootstrap* de 560 plantillas solo para andamiaje; el corpus
real usado está en `data/sintetico/v1/`.

### 6.2 Regenerar el corpus sintético con OpenSimula

El profesor se elige por variables de entorno (por defecto Gemini; se usó DeepSeek
por cuota — ver `docs/decisiones/ADR-005-proveedor-deepseek.md`).

```bash
export DEEPSEEK_API_KEY=...
export SIMULA_PROVIDER=deepseek
export SIMULA_MODEL=deepseek-chat

make smoke          # 2 registros de prueba en C01 y C05
make generar        # N del Anexo A por clase (~7.574)
make convertir      # dedup 13-gramas + partición 70/15/15
```

Corrida desatendida completa:

```bash
DEEPSEEK_API_KEY=... SIMULA_PROVIDER=deepseek bash scripts/run_full_pipeline.sh
# o en paralelo:
PAR=4 INNER=3 bash scripts/generar_paralelo.sh && bash scripts/after_generation.sh
```

### 6.3 Evaluación

```bash
make eval                 # evaluación base → resultados_v6/
python src/evaluar_v6_corregido.py    # evaluación corregida → resultados_v6_corregido/
python src/experimento_cv_real.py     # CV con reales → resultados_v6_cv_real/ (GPU, horas)
make curva                # curva de aprendizaje (P9)
```

### 6.4 Entrenamiento de una sola corrida

```bash
# Clásicos
python pipeline/persona_A_clasicos/modelo_recurrente.py --celda RNN --semilla 42

# Transformers
python pipeline/persona_B_transformers/modelo_transformer.py --modelo distilbeto --semilla 42
```

---

## 7. Datos y privacidad

- El corpus real está **anonimizado** (marcadores tipados + regex de correo,
  teléfono, URL, documento; sin `requester_email`, tokens ni adjuntos) y se usa
  **solo como prueba externa**.
- El dataset se trata bajo la **Ley 1581 de 2012 (protección de datos)**.
  `data/reporte_pii.json` declara la auditoría manual como pendiente.
- **No commitear** claves de API, el CSV crudo con PII (`pqrs_export.csv`) ni
  credenciales de MongoDB. `.gitignore` ya excluye `.env`, `.venv` y modelos.
- Si publicas el repositorio, revisa la licencia/permiso institucional para los
  datos anonimizados antes de hacerlo público.

---

## 8. Subir a un repositorio (GitHub / GitLab)

El paquete está listo para `git init`. Los archivos grandes (corpus y resultados)
pueden ir con **Git LFS** o excluirse.

```bash
cd "PIPELINE PQRS UNIPUTUMAYO"
git init
git add .
git commit -m "Pipeline PQRS UNIPUTUMAYO v6 (datos, modelos, evaluación y API)"

# Repositorio remoto
git branch -M main
git remote add origin git@github.com:<usuario>/<repo>.git
git push -u origin main
```

Con Git LFS (recomendado para CSV grandes):

```bash
git lfs install
git lfs track "data/sintetico/**/*.csv" "data/catalogo_oficinas_v6.csv" \
               "data/taxonomias_v6.json" "resultados_v6/**/*.npz"
git add .gitattributes
```

`.gitignore` ya excluye `.venv/`, `__pycache__/`, `modelos_v6/`, `outputs/` y
`.env`. Si decides **no** publicar el corpus real, añade también:

```
data/real_anonimizado/
data/crudo/
resultados_v6*/real/
```

---

## 9. Decisiones y documentación

| Documento | Contenido |
|---|---|
| `CONTEXTO_PQRS_V6.md` | Memoria completa: decisiones, incidencias, artefactos, pendientes |
| `docs/ANALISIS_DATASET.md` | Correcciones al CSV original y auditoría del corpus |
| `docs/api.md` | Endpoints y ejemplos de la API |
| `docs/EVALUACION_CORREGIDA.md` | Qué cambió y por qué en la reevaluación |
| `docs/EXPERIMENTO_CV_REAL.md` | Diseño del experimento con PQRS reales |
| `docs/decisiones/ADR-001..005` | Catálogo 35 clases, 256 tokens, real solo prueba, afterimage, DeepSeek |
| `docs/plan-reentrenamiento-pqrs-v6.pdf` | Plan rector original |
| `referencia/v5/` | Pipeline de la tesis v5 (predecesor, no se ejecuta aquí) |
| `tools/extraccion/` | Exportación MongoDB → CSV y anonimización |

---

## 10. Limitaciones y pendientes

1. **PII**: falta auditoría manual (50 registros, doble anotación) y reporte de recall.
2. **Taxonomías**: el JSON es un borrador; requiere revisión humana formal.
3. **Profesor DeepSeek**: desviación del plan (Gemini 2.5 Flash), declarada en ADR-005.
4. **Umbral 0,6**: no calibrado sobre el dominio real en el modelo base; el
   experimento CV-real sí aplica *temperature scaling* y mejora la calibración.
5. **Objetivos de desempeño**: el modelo base no los alcanza; con PQRS reales en
   CV se acerca (F1 macro 0,329), pero sigue por debajo de 0,50.
6. **Reproducibilidad fina**: se añadió `num_workers` a mitad de la corrida v6;
   para replicación byte a byte hay que reentrenar las 18 corridas con el código final.
7. **Modelos**: no versionados (2,5 GB); regenerar o usar LFS/release.

---

## 11. Créditos

Trabajo de grado — Institución Universitaria del Putumayo, Ventanilla Única.
Plan rector: *Plan de reentrenamiento PQRS v6*. Implementación y resultados v6:
equipo del proyecto (Kevin, Leyder y colaboradores). Generación sintética basada
en [afterimage](https://github.com/altaidevorg/afterimage) (OpenSimula).
