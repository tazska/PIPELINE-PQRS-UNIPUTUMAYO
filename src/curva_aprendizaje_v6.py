# -*- coding: utf-8 -*-
"""
curva_aprendizaje_v6.py — P9: ¿cuántas PQRS sintéticas hacen falta?
==================================================================
Entrena un modelo proxy (DistilBETO por defecto) con N ∈ {25, 50, 100, 200, 400}
registros por clase y 3 semillas, evalúa macro-F1 en el test sintético y elige
el codo con la regla del plan §5.4:

    N más pequeño cuya ganancia de macro-F1 respecto al escalón anterior
    sea < 1 punto y cuyo IC 95 % se solape con el del escalón siguiente.

Salidas:
    resultados_v6/curva_aprendizaje.csv
    resultados_v6/curva_aprendizaje.png

Uso:
    python src/curva_aprendizaje_v6.py --modelo distilbeto
    python src/curva_aprendizaje_v6.py --epocas 8          # proxy rápido
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "pipeline" / "base_compartida"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_B_transformers"))

import config  # noqa: E402
import preprocessing  # noqa: E402
from label_encoder import CodificadorOficinas  # noqa: E402
from modelo_transformer import (DatasetPQRS, cargar_tokenizer,
                                crear_funcion_predecir, fijar_semilla)  # noqa: E402


def submuestrear(df, n_por_clase, semilla):
    rng = np.random.default_rng(semilla)
    partes = []
    for _, grupo in df.groupby("etiqueta"):
        idx = rng.permutation(len(grupo))[:n_por_clase]
        partes.append(grupo.iloc[idx])
    return pd.concat(partes).reset_index(drop=True)


def entrenar_una(df_train, textos_test, y_test, codificador, nombre_hf,
                 semilla, epocas, dispositivo):
    fijar_semilla(semilla)
    tokenizer = cargar_tokenizer(nombre_hf)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        nombre_hf, num_labels=codificador.num_clases).to(dispositivo)

    textos = [preprocessing.construir_texto_entrada(t, d)
              for t, d in zip(df_train[config.COL_TITULO], df_train[config.COL_DESCRIPCION])]
    etiquetas = codificador.transformar(df_train[config.COL_ETIQUETA].tolist())

    dl = DataLoader(DatasetPQRS(textos, etiquetas, tokenizer),
                    batch_size=config.TRANSFORMER["batch_size"], shuffle=True)
    conteo = np.bincount(etiquetas, minlength=codificador.num_clases).astype(float)
    pesos = torch.tensor(
        np.where(conteo > 0, len(etiquetas) / (codificador.num_clases * np.maximum(conteo, 1)), 0.0),
        dtype=torch.float32).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.AdamW(modelo.parameters(), lr=config.TRANSFORMER["learning_rate"],
                            weight_decay=config.TRANSFORMER["weight_decay"])
    total = len(dl) * epocas
    sched = get_linear_schedule_with_warmup(
        opt, num_warmup_steps=int(total * config.TRANSFORMER["warmup_ratio"]),
        num_training_steps=max(total, 1))

    for _ in range(epocas):
        modelo.train()
        for lote in dl:
            opt.zero_grad()
            salida = modelo(input_ids=lote["input_ids"].to(dispositivo),
                            attention_mask=lote["attention_mask"].to(dispositivo))
            perdida = criterio(salida.logits, lote["labels"].to(dispositivo))
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            sched.step()

    pred, _ = crear_funcion_predecir(modelo, tokenizer, dispositivo)(textos_test)
    return float(f1_score(y_test, pred, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="distilbeto", choices=list(config.MODELOS_HF))
    ap.add_argument("--escalones", default="25,50,100,200,400")
    ap.add_argument("--semillas", default="42,1337,2026")
    ap.add_argument("--epocas", type=int, default=8)
    args = ap.parse_args()

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codificador = CodificadorOficinas().ajustar(config.RUTA_TRAIN)
    train = pd.read_csv(config.RUTA_TRAIN, encoding="utf-8-sig")
    test = pd.read_csv(config.RUTA_TEST, encoding="utf-8-sig")
    textos_test = [preprocessing.construir_texto_entrada(t, d)
                   for t, d in zip(test[config.COL_TITULO], test[config.COL_DESCRIPCION])]
    y_test = codificador.transformar(test[config.COL_ETIQUETA].tolist())
    nombre_hf = config.MODELOS_HF[args.modelo]
    escalones = [int(x) for x in args.escalones.split(",")]
    semillas = [int(x) for x in args.semillas.split(",")]

    filas = []
    for n in escalones:
        vals = []
        for semilla in semillas:
            df_n = submuestrear(train, n, semilla)
            f1 = entrenar_una(df_n, textos_test, y_test, codificador, nombre_hf,
                              semilla, args.epocas, dispositivo)
            vals.append(f1)
            print(f"N={n:4d} semilla={semilla}: F1 macro={f1:.4f} ({len(df_n)} filas)")
        v = np.array(vals)
        filas.append({
            "n_por_clase": n,
            "registros_train": int(len(submuestrear(train, n, semillas[0]))),
            "f1_macro_media": float(v.mean()),
            "f1_macro_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "f1_macro_ic95_low": float(v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v)))
            if len(v) > 1 else float(v[0]),
            "f1_macro_ic95_high": float(v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(len(v)))
            if len(v) > 1 else float(v[0]),
        })

    df = pd.DataFrame(filas)
    salida = Path(config.RUTA_RESULTADOS)
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida / "curva_aprendizaje.csv", index=False, encoding="utf-8-sig")

    # Codo: ganancia < 1 punto y solape de IC con el siguiente escalón
    codo = escalones[-1]
    for i in range(len(filas) - 1):
        actual, siguiente = filas[i], filas[i + 1]
        ganancia = siguiente["f1_macro_media"] - actual["f1_macro_media"]
        solape = (actual["f1_macro_ic95_low"] <= siguiente["f1_macro_ic95_high"] and
                  siguiente["f1_macro_ic95_low"] <= actual["f1_macro_ic95_high"])
        if ganancia < 0.01 and solape:
            codo = actual["n_por_clase"]
            break

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.errorbar(df["n_por_clase"], df["f1_macro_media"],
                    yerr=[df["f1_macro_media"] - df["f1_macro_ic95_low"],
                          df["f1_macro_ic95_high"] - df["f1_macro_media"]],
                    marker="o", capsize=4, label="macro-F1 ± IC 95 %")
        ax.axvline(codo, ls="--", color="gray", label=f"codo N={codo}")
        ax.set_xscale("log")
        ax.set_xlabel("Registros sintéticos por clase (N)")
        ax.set_ylabel("macro-F1 en test sintético")
        ax.set_title("Curva de aprendizaje v6 (proxy DistilBETO)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(salida / "curva_aprendizaje.png", dpi=160)
        print(f"[OK] Figura en {salida / 'curva_aprendizaje.png'}")
    except Exception as e:
        print(f"[AVISO] No se pudo graficar: {e}")

    with open(salida / "curva_aprendizaje.json", "w", encoding="utf-8") as f:
        json.dump({"modelo_proxy": args.modelo, "epocas": args.epocas,
                   "semillas": semillas, "filas": filas, "codo_n_por_clase": codo},
                  f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"Codo sugerido: N={codo} por clase")


if __name__ == "__main__":
    main()
