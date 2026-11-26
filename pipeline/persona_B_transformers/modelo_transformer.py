# -*- coding: utf-8 -*-
"""
modelo_transformer.py — PERSONA B (DistilBERT / DistilBETO / ALBETO)
=====================================================================
Un solo archivo hace fine-tuning de los tres transformers comprimidos: lo único
que cambia es el parámetro `--modelo`.

  python modelo_transformer.py --modelo distilbert
  python modelo_transformer.py --modelo distilbeto
  python modelo_transformer.py --modelo albeto

Depende de la base compartida (config, preprocessing, label_encoder,
data_loader, evaluate). No modificar esos archivos.

Requiere: pip install transformers torch
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "base_compartida"))
import config                                   # noqa: E402
import preprocessing                            # noqa: E402
import data_loader                              # noqa: E402
import evaluate                                 # noqa: E402


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cargar_tokenizer(nombre_hf):
    """
    Carga el tokenizer del modelo, reconstruyéndolo si el publicado está dañado.

    Problema: ALBETO (dccuchile/albert-base-spanish) publica un archivo
    tokenizer.json serializado con una versión antigua de la librería
    `tokenizers`, en el que el vocabulario del modelo Unigram quedó guardado como
    diccionario en lugar de lista. Las versiones actuales lo rechazan con:

        TypeError: argument 'vocab': 'dict' object is not an instance of 'Sequence'

    Por qué no basta con pedir el tokenizer lento: desde transformers 5.x los
    tokenizadores lentos fueron eliminados, de modo que `use_fast=False` se ignora
    y la carga siempre pasa por el tokenizer.json dañado. Se verificó que las tres
    vías habituales (carga por defecto, use_fast=False y la clase AlbertTokenizer
    explícita) fallan con el mismo error bajo transformers 5.16.1.

    Solución: se descargan los archivos del repositorio, se elimina el
    tokenizer.json dañado y se carga desde la copia local. Al no encontrar ese
    archivo, transformers reconstruye el tokenizer a partir de spiece.model, que
    es el vocabulario SentencePiece original del modelo. El resultado es el
    tokenizador correcto del modelo, no una aproximación, por lo que la
    comparación entre los seis modelos no se ve afectada.
    """
    try:
        return AutoTokenizer.from_pretrained(nombre_hf)
    except Exception as e:
        print(f"[AVISO] El tokenizer publicado de {nombre_hf} no se pudo leer "
              f"({type(e).__name__}). Se reconstruye desde spiece.model.")

        from huggingface_hub import snapshot_download
        import shutil

        cache = snapshot_download(nombre_hf, allow_patterns=["*.json", "*.model"])
        destino = os.path.join("/tmp", "tok_" + nombre_hf.replace("/", "_"))
        if os.path.exists(destino):
            shutil.rmtree(destino)
        shutil.copytree(cache, destino, symlinks=False)

        dañado = os.path.join(destino, "tokenizer.json")
        if os.path.exists(dañado):
            os.remove(dañado)

        return AutoTokenizer.from_pretrained(destino)


# =============================================================================
# Dataset
# =============================================================================
class DatasetPQRS(Dataset):
    """
    Tokeniza con el tokenizer del propio modelo preentrenado.

    Nota importante: aquí se usa preprocessing.limpiar_transformer(), NO la
    limpieza clásica. Quitar tildes, puntuación o stopwords degradaría el
    desempeño de un modelo preentrenado sobre texto natural completo.
    """

    def __init__(self, textos, etiquetas, tokenizer):
        self.textos = [preprocessing.limpiar_transformer(t) for t in textos]
        self.etiquetas = etiquetas
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, idx):
        codificado = self.tokenizer(
            self.textos[idx],
            truncation=True,
            padding="max_length",
            max_length=config.MAX_LONGITUD_TRANSFORMER,
            return_tensors="pt")

        return {
            "input_ids": codificado["input_ids"].squeeze(0),
            "attention_mask": codificado["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.etiquetas[idx], dtype=torch.long),
        }


# =============================================================================
# Entrenamiento
# =============================================================================
def entrenar(clave_modelo, semilla=config.SEMILLA):
    fijar_semilla(semilla)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo} | semilla: {semilla}")
    if dispositivo.type == "cpu":
        print("[AVISO] Sin GPU el fine-tuning tarda mucho. "
              "En Colab: Entorno de ejecución > Cambiar tipo > GPU T4.")

    nombre_hf = config.MODELOS_HF[clave_modelo]
    print(f"Modelo preentrenado: {nombre_hf}")

    codificador, (Xtr, ytr), (Xva, yva), (Xte, yte) = data_loader.cargar_todo()

    tokenizer = cargar_tokenizer(nombre_hf)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        nombre_hf, num_labels=codificador.num_clases).to(dispositivo)

    p = config.TRANSFORMER
    dl_train = DataLoader(DatasetPQRS(Xtr, ytr, tokenizer),
                          batch_size=p["batch_size"], shuffle=True,
                          num_workers=4, pin_memory=True)
    dl_val = DataLoader(DatasetPQRS(Xva, yva, tokenizer),
                        batch_size=p["batch_size"],
                        num_workers=4, pin_memory=True)

    # Misma ponderación por clase que usa la ruta clásica: el desbalance del
    # corpus es idéntico para ambas familias, así que la corrección también
    # debe serlo para que la comparación sea justa.
    conteo = np.bincount(ytr, minlength=codificador.num_clases).astype(float)
    pesos = torch.tensor(
        np.where(conteo > 0, len(ytr) / (codificador.num_clases * np.maximum(conteo, 1)), 0.0),
        dtype=torch.float32).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos)

    optimizador = torch.optim.AdamW(modelo.parameters(),
                                    lr=p["learning_rate"],
                                    weight_decay=p["weight_decay"])
    total_pasos = len(dl_train) * p["epocas_max"]
    planificador = get_linear_schedule_with_warmup(
        optimizador,
        num_warmup_steps=int(total_pasos * p["warmup_ratio"]),
        num_training_steps=total_pasos)

    mejor_f1, epocas_sin_mejora = 0.0, 0
    carpeta_modelo = os.path.join(config.RUTA_MODELOS, clave_modelo, f"seed_{semilla}")
    os.makedirs(carpeta_modelo, exist_ok=True)
    ruta_mejor = os.path.join(carpeta_modelo, "modelo.pt")

    historial = []
    epoca_detencion = 0

    for epoca in range(1, p["epocas_max"] + 1):
        epoca_detencion = epoca
        modelo.train()
        perdida_total = 0.0
        for lote in dl_train:
            optimizador.zero_grad()
            salida = modelo(input_ids=lote["input_ids"].to(dispositivo),
                            attention_mask=lote["attention_mask"].to(dispositivo))
            perdida = criterio(salida.logits, lote["labels"].to(dispositivo))
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            planificador.step()
            perdida_total += perdida.item()

        # Validación: además del F1 se registra la confianza, que es la señal que
        # delata un modelo que aún no termina de entrenar.
        modelo.eval()
        predichos, reales, confianzas = [], [], []
        with torch.no_grad():
            for lote in dl_val:
                salida = modelo(input_ids=lote["input_ids"].to(dispositivo),
                                attention_mask=lote["attention_mask"].to(dispositivo))
                probs = torch.softmax(salida.logits, dim=1)
                predichos.extend(probs.argmax(1).cpu().numpy())
                confianzas.extend(probs.max(1).values.cpu().numpy())
                reales.extend(lote["labels"].numpy())

        from sklearn.metrics import f1_score
        f1_val = f1_score(reales, predichos, average="weighted", zero_division=0)
        confianza_val = float(np.mean(confianzas))
        perdida_media = perdida_total / len(dl_train)

        historial.append({"epoca": epoca, "perdida": perdida_media,
                          "f1_val": float(f1_val), "confianza_val": confianza_val})
        print(f"Época {epoca:2d} | pérdida {perdida_media:.4f} "
              f"| F1 val {f1_val:.4f} | confianza {confianza_val:.3f}", flush=True)

        if f1_val > mejor_f1:
            mejor_f1, epocas_sin_mejora = f1_val, 0
            torch.save(modelo.state_dict(), ruta_mejor)
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= p["paciencia_early_stopping"]:
                print(f"Parada temprana en la época {epoca} "
                      f"({p['paciencia_early_stopping']} épocas sin mejorar).")
                break

    print(f"\nMejor F1 en validación: {mejor_f1:.4f}")
    modelo.load_state_dict(torch.load(ruta_mejor, map_location=dispositivo))
    return modelo, tokenizer, codificador, (Xte, yte), dispositivo, historial, epoca_detencion


# =============================================================================
# Interfaz común del Objetivo 2 (idéntica a la de la ruta clásica)
# =============================================================================
def crear_funcion_predecir(modelo, tokenizer, dispositivo):
    def predecir(textos):
        modelo.eval()
        textos_limpios = [preprocessing.limpiar_transformer(t) for t in textos]

        probabilidades = []
        tamano_lote = config.TRANSFORMER["batch_size"]
        with torch.no_grad():
            for i in range(0, len(textos_limpios), tamano_lote):
                lote = textos_limpios[i:i + tamano_lote]
                codificado = tokenizer(lote, truncation=True,
                                       padding="max_length",
                                       max_length=config.MAX_LONGITUD_TRANSFORMER,
                                       return_tensors="pt")
                salida = modelo(
                    input_ids=codificado["input_ids"].to(dispositivo),
                    attention_mask=codificado["attention_mask"].to(dispositivo))
                probabilidades.append(
                    torch.softmax(salida.logits, dim=1).cpu().numpy())

        probabilidades = np.vstack(probabilidades)
        return probabilidades.argmax(axis=1), probabilidades

    return predecir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True,
                        choices=["distilbert", "distilbeto", "albeto"])
    parser.add_argument("--semilla", type=int, default=config.SEMILLA)
    args = parser.parse_args()

    (modelo, tokenizer, codificador, (Xte, yte),
     dispositivo, historial, epoca_detencion) = entrenar(args.modelo, args.semilla)

    nombres = {"distilbert": "DistilBERT", "distilbeto": "DistilBETO",
               "albeto": "ALBETO"}
    carpeta = os.path.join(config.RUTA_RESULTADOS, args.modelo, f"seed_{args.semilla}")
    os.makedirs(carpeta, exist_ok=True)

    resultados, predichos, _ = evaluate.evaluar_modelo(
        nombre_modelo=nombres[args.modelo],
        funcion_predecir=crear_funcion_predecir(modelo, tokenizer, dispositivo),
        textos=Xte,
        etiquetas_reales=yte,
        codificador=codificador,
        familia="transformer")

    evaluate.guardar_resultados(resultados, predichos, yte, codificador, carpeta=carpeta)

    _, _, (Xva, yva), _ = data_loader.cargar_todo()
    evaluate.guardar_probabilidades(
        nombre_modelo=nombres[args.modelo],
        funcion_predecir=crear_funcion_predecir(modelo, tokenizer, dispositivo),
        textos_val=Xva, y_val=yva, textos_test=Xte, y_test=yte,
        ruta_checkpoint=os.path.join(config.RUTA_MODELOS, args.modelo,
                                     f"seed_{args.semilla}", "modelo.pt"),
        carpeta=carpeta)

    evaluate.diagnosticar_convergencia(
        nombre_modelo=nombres[args.modelo],
        historial=historial,
        epoca_detencion=epoca_detencion,
        confianza_final=resultados["confianza_promedio"],
        epocas_max=config.TRANSFORMER["epocas_max"], carpeta=carpeta)

    with open(os.path.join(carpeta, "seed.json"), "w", encoding="utf-8") as f:
        import json as _json
        _json.dump({"semilla": args.semilla, "modelo": args.modelo}, f, indent=2)


if __name__ == "__main__":
    main()
