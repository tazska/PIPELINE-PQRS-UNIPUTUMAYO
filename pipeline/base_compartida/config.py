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

# --- Rutas (v6: rutas absolutas relativas al paquete) ------------------------
from pathlib import Path as _Path

RAIZ = _Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
VERSION_DATOS = "v6"
# Particiones sintéticas (bootstrap o generadas con afterimage/OpenSimula).
# El corpus real anonimizado vive aparte y NUNCA entra a entrenamiento.
RUTA_TRAIN = str(DATA / "sintetico" / "v1" / f"train_{VERSION_DATOS}.csv")
RUTA_VAL = str(DATA / "sintetico" / "v1" / f"val_{VERSION_DATOS}.csv")
RUTA_TEST = str(DATA / "sintetico" / "v1" / f"test_{VERSION_DATOS}.csv")
RUTA_TEST_REAL = str(DATA / "real_anonimizado" / "v1" / f"test_real_{VERSION_DATOS}.csv")
RUTA_LABEL_MAP = str(DATA / f"label_map_{VERSION_DATOS}.json")
RUTA_RESULTADOS = str(RAIZ / f"resultados_{VERSION_DATOS}")
RUTA_MODELOS = str(RAIZ / f"modelos_{VERSION_DATOS}")

# --- Columnas del dataset -----------------------------------------------------
COL_TITULO = "titulo"
COL_DESCRIPCION = "descripcion"
COL_OBJETIVO = "oficina_responsable"   # variable a predecir (Objetivo 1)
COL_ETIQUETA = "etiqueta"

# --- Entrada del modelo -------------------------------------------------------
# Contrato definido en el Objetivo 2: Titulo + Descripcion -> Oficina
# El título puede venir vacío (~13% del corpus, hallazgo de las entrevistas),
# por eso siempre se concatena con la descripción y nunca se usa solo.
SEPARADOR_CAMPOS = " . "

# --- Longitud de secuencia ----------------------------------------------------
# v6: el texto real llega a ~5.300 caracteres y el percentil 95 ronda 1.870.
# Los transformers usan 256 tokens (plan §3 y P7); la ruta clásica conserva 128.
MAX_LONGITUD = 128
MAX_LONGITUD_CLASICO = 128
MAX_LONGITUD_TRANSFORMER = 256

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
