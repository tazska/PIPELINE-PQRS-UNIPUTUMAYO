# -*- coding: utf-8 -*-
"""
api/app.py — Servicio de inferencia v6 (P11)
============================================
FastAPI + Uvicorn. Expone el modelo entrenado con umbral de revisión humana.

Endpoints:
    GET  /health
    GET  /models
    POST /predict
    POST /predict/batch
    GET  /metrics/{modelo}

Privacidad: el texto de entrada NO se registra en logs.

Arranque:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "pipeline" / "base_compartida"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_A_clasicos"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_B_transformers"))

import config  # noqa: E402
import preprocessing  # noqa: E402

CLASICOS = {"rnn", "lstm", "gru"}
TRANSFORMERS = {"distilbert", "distilbeto", "albeto"}
NOMBRES = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU",
           "distilbert": "DistilBERT", "distilbeto": "DistilBETO", "albeto": "ALBETO"}
MAX_TEXTO = 20000


class PQRSIn(BaseModel):
    titulo: str = Field(default="", max_length=500)
    descripcion: str = Field(min_length=1, max_length=MAX_TEXTO)


class PQRSBatchIn(BaseModel):
    items: list[PQRSIn] = Field(min_length=1, max_length=100)


app = FastAPI(title="SVU AI · Clasificador PQRS v6", version="1.0.0")


def _cargar_etiquetas(ruta_modelo: Path):
    with open(ruta_modelo / ".." / ".." / ".." / "data" / "label_map_v6.json", encoding="utf-8") as f:
        mapa = json.load(f)
    return {i: nombre for nombre, i in mapa.items()}


@lru_cache(maxsize=1)
def cargar_modelo(clave: str = "distilbeto", semilla: int = 42):
    carpeta = Path(config.RUTA_MODELOS) / clave / f"seed_{semilla}"
    ruta = carpeta / "modelo.pt"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el modelo {clave}/seed_{semilla}")

    from label_encoder import CodificadorOficinas
    codificador = CodificadorOficinas().ajustar(config.RUTA_TRAIN)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if clave in CLASICOS:
        from modelo_recurrente import (ClasificadorRecurrente,
                                       crear_funcion_predecir)
        vocabulario = preprocessing.VocabularioClasico().cargar(
            str(carpeta / "vocabulario_v6.json"))
        modelo = ClasificadorRecurrente(vocabulario.tamano, codificador.num_clases,
                                        NOMBRES[clave]).to(dispositivo)
        modelo.load_state_dict(torch.load(ruta, map_location=dispositivo))
        modelo.eval()
        predecir = crear_funcion_predecir(modelo, vocabulario, dispositivo)
    else:
        from transformers import AutoModelForSequenceClassification
        from modelo_transformer import cargar_tokenizer, crear_funcion_predecir
        nombre_hf = config.MODELOS_HF[clave]
        modelo = AutoModelForSequenceClassification.from_pretrained(
            nombre_hf, num_labels=codificador.num_clases)
        modelo.load_state_dict(torch.load(ruta, map_location=dispositivo))
        modelo.to(dispositivo).eval()
        tokenizer = cargar_tokenizer(nombre_hf)
        predecir = crear_funcion_predecir(modelo, tokenizer, dispositivo)

    return {"clave": clave, "semilla": semilla, "modelo": modelo,
            "codificador": codificador, "dispositivo": dispositivo,
            "predecir": predecir, "version": f"v6-{clave}-seed{semilla}"}


def _predecir(items: list[PQRSIn], clave: str):
    paquete = cargar_modelo(clave)
    codificador = paquete["codificador"]
    textos = [preprocessing.construir_texto_entrada(i.titulo, i.descripcion)
              for i in items]
    ids, probs = paquete["predecir"](textos)
    probs = np.asarray(probs)
    resultados = []
    for fila in probs:
        orden = np.argsort(-fila)[:3]
        confianza = float(fila[orden[0]])
        resultados.append({
            "oficina": codificador.id_a_oficina[int(orden[0])],
            "confianza": confianza,
            "top3": [{"oficina": codificador.id_a_oficina[int(i)],
                      "probabilidad": float(fila[i])} for i in orden],
            "requiere_revision": bool(confianza < config.UMBRAL_CONFIANZA),
            "version_modelo": paquete["version"],
        })
    return resultados


@app.get("/health")
def health():
    try:
        p = cargar_modelo()
        return {"status": "ok", "version_modelo": p["version"],
                "modelo": NOMBRES[p["clave"]], "semilla": p["semilla"],
                "umbral_revision": config.UMBRAL_CONFIANZA}
    except Exception as e:
        return {"status": "degradado", "detalle": str(e),
                "umbral_revision": config.UMBRAL_CONFIANZA}


@app.get("/models")
def models():
    disponibles = []
    for clave in list(CLASICOS) + list(TRANSFORMERS):
        for semilla in (42, 1337, 2026):
            ruta = Path(config.RUTA_MODELOS) / clave / f"seed_{semilla}" / "modelo.pt"
            if ruta.exists():
                disponibles.append({"modelo": NOMBRES[clave], "clave": clave,
                                    "semilla": semilla})
    return {"modelos": disponibles}


@app.post("/predict")
def predict(item: PQRSIn):
    try:
        return _predecir([item], "distilbeto")[0]
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/predict/batch")
def predict_batch(lote: PQRSBatchIn):
    try:
        return {"resultados": _predecir(lote.items, "distilbeto")}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/metrics/{modelo}")
def metrics(modelo: str):
    if modelo not in list(CLASICOS) + list(TRANSFORMERS):
        raise HTTPException(status_code=404, detail="Modelo desconocido")
    ruta = Path(config.RUTA_RESULTADOS) / "real" / f"{modelo}_metricas_reales.json"
    if not ruta.exists():
        raise HTTPException(status_code=404, detail="Métricas no disponibles")
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
