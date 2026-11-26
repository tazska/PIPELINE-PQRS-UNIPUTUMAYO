# Pipeline PQRS — análisis restringido a los modelos Transformer

Alcance: solo **DistilBERT**, **DistilBETO** y **ALBETO** (`persona_B_transformers/modelo_transformer.py`). Se excluyen RNN/LSTM/GRU. Las tres rutas comparten dataset, etiquetas y métricas; solo cambia el modelo preentrenado.

---

## 0. Explicación didáctica: cómo aprende y cómo se comprueba

### 0.1 La idea central: aprendizaje supervisado con "flashcards"

El modelo **no entiende** el texto como una persona ni aplica reglas del tipo "si dice *libro* → Biblioteca". Aprende **asociaciones estadísticas** entre patrones de palabras y oficinas a partir de ejemplos ya resueltos:

```
TEXTO: "solicito la renovación del préstamo del material bibliográfico..."  → Biblioteca
TEXTO: "solicito la expedición del certificado de retención en la fuente..." → Contabilidad
TEXTO: "reclamo por cobro injustificado de recargos de matrícula..."          → Vicerrectoria Administrativo
```

La oficina **no** va dentro del texto: es la respuesta que el modelo debe aprender a producir. El texto se parte en *tokens* con el tokenizer de cada modelo (`modelo_transformer.py:110`), se recorta/rellena a 128 posiciones y cada token se vuelve un id numérico. Dentro del transformer, los embeddings convierten cada id en un vector, la atención combina el contexto (p. ej. `préstamo` + `libro` + `renovación` se refuerzan) y la capa final produce **26 logits**, uno por oficina. Softmax los convierte en probabilidades que suman 1 (`modelo_transformer.py:249`) y `argmax` elige la oficina.

### 0.2 El bucle de aprendizaje

Al inicio los pesos son aleatorios. El ciclo se repite miles de veces (`modelo_transformer.py:175-221`):

```
1. Tomar un lote de 16 PQRs de entrenamiento
2. Pasar cada texto → 26 probabilidades
3. Comparar con la oficina correcta (answer key)
4. Calcular el error (cross-entropy = -log(prob. de la clase correcta))
5. Backpropagation: identificar qué pesos causaron el error
6. AdamW ajusta esos pesos un poquito
7. Repetir con el siguiente lote
```

| Prob. que dio a la oficina correcta | Loss | Interpretación |
|---|---|---|
| 0.90 | 0.11 | Casi perfecto, ajuste pequeño |
| 0.50 | 0.69 | Dudando |
| 0.10 | 2.30 | Muy mal |
| 0.01 | 4.60 | Catastrófico, ajuste fuerte |

Dos correcciones importantes del código: **pesos por clase** (`modelo_transformer.py:153-157`) para que las oficinas raras no se ignoren por el desbalance, y **parada temprana** (`modelo_transformer.py:213-221`), que guarda el mejor modelo según F1 de validación en vez de la última época.

El resultado no es memorización de frases: son patrones distribuidos que permiten clasificar PQRS nuevas, apoyados en el conocimiento del español que el modelo preentrenado ya trae.

### 0.3 Cómo se comprueba

"Correcto" = la oficina predicha coincide con la oficina que **realmente atendió** la PQRS en el histórico. No es verdad absoluta: si el histórico tiene errores de enrutamiento humano, el modelo los hereda.

El dataset se parte en train (796) / validación (99) / test (99). Validación se usa *durante* el entrenamiento para elegir la mejor época; **test no se toca hasta el final** y mide generalización. La partición v5 es agrupada (`construir_dataset_v5.py:149`): elimina duplicados y casi-duplicados (≥ 0.90) y los mantiene en el mismo grupo, verificando 0 fuga entre train/val/test. En v3, 33 de 55 casos de test eran idénticos o casi idénticos a train, lo que inflaba el accuracy.

Para cada caso de test se compara predicción vs. realidad y se acumula en la **matriz de confusión** (`evaluate.py:247`). De ahí salen accuracy, F1 weighted, F1 macro, top-3, cobertura sobre el umbral y accuracy sobre umbral (`evaluate.py:163-210`). Ejemplo real: DistilBERT manda 10 PQRS de Contabilidad a Vicerrectoría Administrativo; tiene sentido porque ambas hablan de dinero, matrícula y pagos, lo que confirma que aprende asociaciones semánticas, no reglas rígidas.

El **umbral 0.6** (`evaluate.py:177`) es la autoconciencia del sistema: si `max(prob) ≥ 0.6` asigna solo; si no, deriva a revisión humana. Se verifica que esa confianza sea real (calibración): DistilBETO sube de 85.5 % a 92.1 % de acierto al pasar de 0.6 a 0.8 (bien calibrado), mientras DistilBERT apenas mejora de 65.5 % a 69.0 % (sobreconfiado). Por último, `diagnosticar_convergencia` (`evaluate.py:30`) descarta modelos a medio entrenar, como ALBETO.

### 0.4 Ejemplo completo

> **Título:** Solicitud de renovación de préstamo
> **Descripción:** "solicito la renovación del préstamo del material bibliográfico que actualmente tengo a mi cargo..."

```
texto → tokenizer → transformer → logits → softmax
      → [0.04, 0.01, ..., 0.78 (Biblioteca), 0.03, ...]
      → argmax = Biblioteca ; max = 0.78 ≥ 0.6 → asignación automática
```

La etiqueta real de esa PQRS era `Biblioteca` → `predicho == real` → acierto (suma en la diagonal). Si hubiera predicho `Recursos Físicos`, suma en la celda `[Biblioteca, Recursos Físicos]` y bajan las métricas de Biblioteca. Sobre 99 casos, esas sumas producen la matriz y de ella salen todas las métricas.

**En una frase:** el modelo aprende mirando miles de PQRS ya enrutadas y ajustando sus pesos para que cada texto produzca alta probabilidad en la oficina correcta; y se comprueba midiendo, en un test agrupado y sin fuga, cuántas veces su predicción coincide con la oficina real.

---

## 1. Cómo determina a qué dependencia pertenece cada PQR

### 1.1 La tarea es clasificación multiclase de 26 oficinas

La etiqueta objetivo es `oficina_responsable` (`config.py:36`), construida desde las fuentes como la oficina que realmente atendió la PQRS (`construir_dataset_v5.py:89`). El codificador genera 26 ids **solo desde train** (`label_encoder.py:30`), evitando reservar salidas para clases que solo existen en test.

### 1.2 Entrada: título + descripción, tokenizados por el propio modelo

- Texto de entrada: `construir_texto_entrada()` concatena título y descripción con `" . "` (`preprocessing.py:48`).
- Limpieza transformer: **mínima**, solo normaliza espacios; conserva tildes, puntuación y stopwords (`preprocessing.py:161`). Es deliberado: los tres modelos fueron preentrenados con texto natural.
- Tokenización: la hace el tokenizer de cada modelo, con `max_length = 128` (`config.py:48`) y `padding="max_length"` (`modelo_transformer.py:110`).
- Detalle específico de ALBETO: su `tokenizer.json` publicado está dañado; el pipeline lo descarga, elimina ese archivo y lo reconstruye desde `spiece.model` (`cargar_tokenizer`, `modelo_transformer.py:43`). No es una aproximación: es el tokenizador correcto del modelo.

### 1.3 El modelo produce logits → softmax → 26 probabilidades → argmax

`AutoModelForSequenceClassification` se carga con `num_labels = 26` (`modelo_transformer.py:141`). En inferencia (`crear_funcion_predecir`, `modelo_transformer.py:231`):

```python
salida = modelo(input_ids=..., attention_mask=...)
probabilidades.append(torch.softmax(salida.logits, dim=1).cpu().numpy())
...
return probabilidades.argmax(axis=1), probabilidades
```

- `softmax` convierte los 26 logits en una distribución que suma 1 por fila.
- `argmax` = **dependencia predicha**.
- El id se traduce a nombre con `CodificadorOficinas.invertir` (`label_encoder.py:67`).

### 1.4 El umbral decide si se asigna o se deriva a humano

Criterio real de operación (`config.py:97`, `evaluate.py:177`):

```python
confianza_maxima = probabilidades.max(axis=1)
sobre_umbral = confianza_maxima >= config.UMBRAL_CONFIANZA   # 0.6
```

- `max(prob) ≥ 0.6` → se enruta automáticamente a esa dependencia.
- `max(prob) < 0.6` → **no se asigna**; va a revisión humana.
- Se calcula además **top-3** (`evaluate.py:186`) para apoyar la revisión.

> Importante: el pipeline **no verifica internamente** que la asignación sea correcta. La "corrección" se mide después, contra etiquetas reales, y en producción se controla con el umbral + revisión humana.

---

## 2. Cómo sabe que está correcto

### 2.1 Contra qué se compara

Cada fila de test trae la oficina real. `evaluar_modelo` (`evaluate.py:124`) compara `ids_predichos` con `etiquetas_reales` y calcula las métricas del Objetivo 4.

### 2.2 Métricas (`evaluate.py:163-210`)

| Métrica | Qué responde |
|---|---|
| `accuracy` / `tasa_enrutamiento_correcto` | % de PQRS enrutadas a la oficina correcta |
| `f1_weighted` | corrección ponderada por volumen de cada oficina |
| `f1_macro` | promedio por clase; castiga oficinas minoritarias |
| `accuracy_top3` | la oficina correcta está entre las 3 primeras |
| `cobertura_automatica` | % de casos que superan el umbral 0.6 |
| `accuracy_sobre_umbral` | precisión **solo** en los casos decididos automáticamente |

### 2.3 La medición es honesta: partición v5 agrupada

`construir_dataset_v5.py` elimina ambigüedades (`:131`), duplicados exactos (`:138`) y agrupa casi-duplicados con similitud ≥ 0.90 (`:108`); luego parte 80/10/10 **por grupos** con `StratifiedGroupKFold` (`:149`). Verificación (`:176-196`): 0 grupos compartidos, 0 textos exactos compartidos, 0 casi-duplicados test/val contra train y **26 clases en los tres conjuntos**. Dataset: 994 registros, train/val/test = 796/99/99.

### 2.4 Diagnóstico de convergencia

`diagnosticar_convergencia` (`evaluate.py:30`) marca como no concluyente un modelo que no se compromete: confianza final < 0.50, agotamiento de épocas o F1 de validación aún subiendo.

### 2.5 Calibración del umbral (solo transformers, test = 99 casos)

Recalculado desde `*_probabilidades.npz`:

| Modelo | Umbral | Cobertura | Accuracy sobre umbral |
|---|---|---|---|
| DistilBERT | 0.5 | 0.91 | 0.644 |
| DistilBERT | 0.6 | 0.88 | 0.655 |
| DistilBERT | 0.8 | 0.72 | 0.690 |
| DistilBETO | 0.5 | 0.81 | 0.825 |
| DistilBETO | 0.6 | 0.63 | 0.855 |
| DistilBETO | 0.8 | 0.38 | 0.921 |
| ALBETO | 0.6 | 0.06 | 0.333 |
| ALBETO | 0.8 | 0.00 | — |

Lectura clave: en **DistilBETO** la precisión sube al subir el umbral (0.825 → 0.921), señal de que sus probabilidades están **calibradas**. En **DistilBERT** la precisión casi no cambia (0.64 → 0.69) pese a exigir 0.8: está **sobreconfiado**. **ALBETO** prácticamente se abstiene (cobertura 6 %).

---

## 3. Resultados (solo transformers, test = 99 casos, 26 clases)

| Modelo | Accuracy | F1 weighted | F1 macro | Top-3 | Cobertura @0.6 | Acc. sobre umbral | Confianza | ms/PQRS | Tamaño |
|---|---|---|---|---|---|---|---|---|---|
| **DistilBETO** | **0.737** | **0.695** | **0.534** | 0.859 | 0.626 | 0.855 | 0.686 | 4.10 | 257 MB |
| DistilBERT | 0.616 | 0.558 | 0.374 | **0.909** | 0.879 | 0.655 | 0.874 | 4.12 | 516 MB |
| ALBETO* | 0.455 | 0.432 | 0.288 | 0.667 | 0.061 | 0.333 | 0.289 | 8.32 | 45 MB |

\* ALBETO **no convergió** (`albeto_historial.json`: confianza 0.289 < 0.50, 1 alerta). Su fila no debe citarse como conclusión.

### Convergencia

| Modelo | ¿Convergió? | Épocas | Mejor F1 val (época) | Confianza final |
|---|---|---|---|---|
| DistilBERT | Sí | 23 (parada temprana) | 0.694 (17) | 0.874 |
| DistilBETO | Sí | 13 (parada temprana) | 0.634 (7) | 0.686 |
| ALBETO | **No** | 14 | 0.366 (8) | 0.289 |

### Errores principales (matriz de confusión)

- **DistilBERT** (38 errores): el caso dominante es `Contabilidad → Vicerrectoría Administrativo` (10). Le siguen `OTRAS_DEPENDENCIAS → Internacionalización` (4) y `Registro y Control Académico → Vicerrectoría Académica` (3).
- **DistilBETO** (26 errores): `OTRAS_DEPENDENCIAS → Admisiones` (5), `Internacionalización → Comunicaciones` (5), `Registro y Control Académico → Vicerrectoría Académica` (4).
- **ALBETO** (54 errores): `Contabilidad → Vicerrectoría Administrativo` (7), `OTRAS_DEPENDENCIAS → Internacionalización` (6), `Internacionalización → Vicerrectoría Académica` (5).

Las confusiones no son aleatorias: se concentran entre oficinas con funciones vecinas (administrativas, académicas) y en la clase agregada `OTRAS_DEPENDENCIAS`.

### Clases con F1 = 0

| Modelo | Clases con F1=0 |
|---|---|
| DistilBETO | 8 de 26 |
| DistilBERT | 12 de 26 |
| ALBETO | 15 de 26 |

Se explica por el soporte: varias oficinas tienen **1 solo caso de test**, así que un único error anula su F1 y hunde el macro. Por eso `f1_weighted` (0.695 en DistilBETO) es más representativo que `f1_macro`.

---

## 4. Veredicto (solo transformers)

1. **DistilBETO es el modelo correcto para producción**: mejor accuracy (0.737), mejor F1 weighted (0.695) y mejor F1 macro (0.534), con convergencia limpia y probabilidades calibradas. A 0.6 enruta sola el 63 % de los casos con 85.5 % de acierto; subiendo a 0.8 llega a 92.1 % de acierto cubriendo el 38 %.
2. **DistilBERT** tiene el mejor top-3 (0.909) y la mayor cobertura (0.879), pero está **sobreconfiado**: su `accuracy_sobre_umbral` (0.655) es baja y no mejora al exigir más confianza. Sirve mejor como **segunda opinión / ranking top-3** que como decisor automático.
3. **ALBETO no es utilizable** en este estado: no convergió y su cobertura automática es 6 %. Requiere reentrenamiento (más épocas / ajuste) antes de compararlo.

En conjunto: el pipeline determina la dependencia con un clasificador transformer que tokeniza título+descripción, aplica softmax sobre 26 oficinas y toma el argmax, condicionado al umbral 0.6; y "sabe que está correcto" porque mide contra etiquetas reales en un test agrupado y libre de fuga, con accuracy/F1/top-3/cobertura, matriz de confusión, calibración del umbral y un diagnóstico de convergencia que descarta modelos a medio entrenar.
