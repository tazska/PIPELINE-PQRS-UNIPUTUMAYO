# -*- coding: utf-8 -*-
"""
config.py — CONFIGURACIÓN COMPARTIDA
=====================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

Toda la configuración experimental vive aquí. Si cada persona usa valores
distintos (semilla, longitud de secuencia, batch size, métricas), la comparación
entre los 6 modelos del Objetivo 4 deja de ser válida.

Regla: si necesitas cambiar algo de este archivo, se cambia para AMBOS y se
vuelven a entrenar TODOS los modelos ya entrenados.
"""

# --- Reproducibilidad ---------------------------------------------------------
SEMILLA = 42

# --- Rutas (ajustar solo la raíz según dónde trabajes) ------------------------
# En Google Colab con Drive montado, algo como:
#   RAIZ = "/content/drive/MyDrive/tesis_pqrs"
RAIZ = "."
# v5 (10-oct-2026): partición sin duplicados ni casi-duplicados entre conjuntos.
# La v3 tenía 33 de 55 registros de prueba idénticos a registros de entrenamiento
# (ver construir_dataset_v5.py). Los archivos v3 se conservan solo como registro.
VERSION_DATOS = "v5"
RUTA_TRAIN = f"{RAIZ}/data/train_{VERSION_DATOS}.csv"
RUTA_VAL = f"{RAIZ}/data/val_{VERSION_DATOS}.csv"
RUTA_TEST = f"{RAIZ}/data/test_{VERSION_DATOS}.csv"
RUTA_LABEL_MAP = f"{RAIZ}/data/label_map_{VERSION_DATOS}.json"
RUTA_RESULTADOS = f"{RAIZ}/resultados_{VERSION_DATOS}"
RUTA_MODELOS = f"{RAIZ}/modelos_{VERSION_DATOS}"

# --- Columnas del dataset -----------------------------------------------------
COL_TITULO = "titulo"
COL_DESCRIPCION = "descripcion"
COL_OBJETIVO = "oficina_responsable"   # variable a predecir (Objetivo 1)

# --- Entrada del modelo -------------------------------------------------------
# Contrato definido en el Objetivo 2: Titulo + Descripcion -> Oficina
# El título puede venir vacío (~13% del corpus, hallazgo de las entrevistas),
# por eso siempre se concatena con la descripción y nunca se usa solo.
SEPARADOR_CAMPOS = " . "

# --- Longitud de secuencia ----------------------------------------------------
# 128 tokens: definido en el Objetivo 2 a partir del máximo real del corpus
# (137 palabras en la descripción más extensa) con margen para tokenización
# subword de los transformers.
MAX_LONGITUD = 128

# --- Hiperparámetros: ruta clásica (RNN / LSTM / GRU) -------------------------
CLASICO = {
    "dim_embedding": 200,
    "dim_oculta": 128,
    "num_capas": 1,
    "bidireccional": True,
    "dropout": 0.3,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "epocas_max": 40,
    "paciencia_early_stopping": 6,
    "min_frecuencia_vocab": 1,   # corpus pequeño: no descartamos palabras raras
}

# --- Hiperparámetros: ruta transformer (DistilBERT / DistilBETO / ALBETO) -----
# El presupuesto de entrenamiento (epocas_max y paciencia) es IDÉNTICO al de la
# ruta clásica, de modo que ninguna familia tiene ventaja por entrenar más tiempo.
# Lo único que difiere es el learning rate, y debe diferir: ajustar un modelo
# preentrenado requiere pasos mucho más pequeños que entrenar uno desde cero.
TRANSFORMER = {
    "batch_size": 16,
    "learning_rate": 5e-5,
    "epocas_max": 40,
    "paciencia_early_stopping": 6,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
}

# --- Criterios de convergencia -----------------------------------------------
# Un modelo se considera mal entrenado si termina con una confianza promedio por
# debajo de este valor: significa que reparte la probabilidad entre muchas clases
# en lugar de decidirse, señal característica de entrenamiento incompleto.
CONFIANZA_MINIMA_ESPERADA = 0.50

# --- Identificadores de los modelos preentrenados (HuggingFace) ---------------
# Identificadores verificados contra huggingface.co el 27-09-2026.
# Los modelos en español son de dccuchile (grupo que publicó BETO y ALBETO),
# no de CenIA: ese identificador ya no resuelve.
MODELOS_HF = {
    "distilbert": "distilbert-base-multilingual-cased",
    "distilbeto": "dccuchile/distilbert-base-spanish-uncased",
    "albeto": "dccuchile/albert-base-spanish",
}

# --- Umbral de confianza (Objetivo 2) ----------------------------------------
# Por debajo de este valor el pipeline NO asigna automáticamente: deriva a
# revisión humana. Se calibra empíricamente en el Objetivo 4.
UMBRAL_CONFIANZA = 0.6

# --- Métricas obligatorias (Objetivo 4) --------------------------------------
# Las mismas para los 6 modelos, sin excepción.
METRICAS = [
    "accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "f1_macro",
    "tiempo_inferencia_ms",
]
