# -*- coding: utf-8 -*-
"""
evaluar_real_v6.py
==================
Evalúa un transformer ya entrenado sobre las 523 PQRS reales anonimizadas.
El corpus real nunca participó en generación, ajuste ni selección del modelo.

Uso:
    python src/evaluar_real_v6.py --modelo distilbeto
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "pipeline" / "base_compartida"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_B_transformers"))

import config  # noqa: E402
import preprocessing  # noqa: E402
import evaluate  # noqa: E402
from label_encoder import CodificadorOficinas  # noqa: E402
from modelo_transformer import cargar_tokenizer, crear_funcion_predecir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, choices=["distilbert", "distilbeto", "albeto"])
    ap.add_argument("--checkpoint", default="")
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else Path(config.RUTA_MODELOS) / f"{args.modelo}_mejor.pt"
    if not checkpoint.exists():
        raise SystemExit(f"No existe el checkpoint {checkpoint}. Entrena primero con `make train`.")

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codificador = CodificadorOficinas().ajustar(config.RUTA_TRAIN)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        config.MODELOS_HF[args.modelo], num_labels=codificador.num_clases)
    modelo.load_state_dict(torch.load(checkpoint, map_location=dispositivo))
    modelo.to(dispositivo)
    tokenizer = cargar_tokenizer(config.MODELOS_HF[args.modelo])

    df = pd.read_csv(config.RUTA_TEST_REAL, encoding="utf-8-sig")
    textos = [preprocessing.construir_texto_entrada(t, d)
              for t, d in zip(df[config.COL_TITULO], df[config.COL_DESCRIPCION])]
    etiquetas = codificador.transformar(df[config.COL_ETIQUETA].tolist())

    nombres = {"distilbert": "DistilBERT", "distilbeto": "DistilBETO", "albeto": "ALBETO"}
    resultados, predichos, _ = evaluate.evaluar_modelo(
        nombre_modelo=f"{nombres[args.modelo]} (real)",
        funcion_predecir=crear_funcion_predecir(modelo, tokenizer, dispositivo),
        textos=textos,
        etiquetas_reales=etiquetas,
        codificador=codificador,
        familia="transformer",
    )
    carpeta = Path(config.RUTA_RESULTADOS) / "real"
    evaluate.guardar_resultados(resultados, predichos, etiquetas, codificador, carpeta=str(carpeta))

    apoyo = df[["clase_nombre"]].copy()
    apoyo["predicho"] = [codificador.id_a_oficina[int(i)] for i in predichos]
    apoyo.to_csv(carpeta / f"{nombres[args.modelo].lower()}_predicciones_reales.csv",
                 index=False, encoding="utf-8-sig")
    print(f"[OK] Evaluación real guardada en {carpeta}")


if __name__ == "__main__":
    main()
