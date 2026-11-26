# -*- coding: utf-8 -*-
"""
modelo_recurrente.py — RUTA CLÁSICA (RNN / LSTM / GRU) · v6
============================================================
Un solo archivo entrena los tres modelos clásicos para las 35 clases v6.
Protocolo idéntico al de los transformers (plan P7): mismos datos, mismo
presupuesto de épocas, misma ponderación por clase y misma interfaz
`predecir(textos) -> (ids, probabilidades)`.

  python modelo_recurrente.py --celda RNN  --semilla 42
  python modelo_recurrente.py --celda LSTM --semilla 1337
  python modelo_recurrente.py --celda GRU  --semilla 2026

Guarda:
  modelos_v6/<celda>/seed_<n>/modelo.pt
  modelos_v6/<celda>/seed_<n>/vocabulario_v6.json
  resultados_v6/<celda>/seed_<n>/...

Requiere: pip install torch scikit-learn
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


class ClasificadorRecurrente(nn.Module):
    """Embedding -> recurrente (RNN/LSTM/GRU) -> dropout -> lineal."""

    def __init__(self, tamano_vocab, num_clases, tipo_celda="LSTM"):
        super().__init__()
        p = config.CLASICO
        self.tipo_celda = tipo_celda.upper()

        self.embedding = nn.Embedding(tamano_vocab, p["dim_embedding"], padding_idx=0)

        celdas = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
        if self.tipo_celda not in celdas:
            raise ValueError("tipo_celda debe ser RNN, LSTM o GRU")

        kwargs = dict(input_size=p["dim_embedding"],
                      hidden_size=p["dim_oculta"],
                      num_layers=p["num_capas"],
                      batch_first=True,
                      bidirectional=p["bidireccional"])
        if self.tipo_celda == "RNN":
            kwargs["nonlinearity"] = "tanh"
        self.recurrente = celdas[self.tipo_celda](**kwargs)

        dim_salida = p["dim_oculta"] * (2 if p["bidireccional"] else 1)
        self.dropout = nn.Dropout(p["dropout"])
        self.salida = nn.Linear(dim_salida, num_clases)

    def forward(self, x, longitudes):
        emb = self.embedding(x)
        empaquetado = nn.utils.rnn.pack_padded_sequence(
            emb, longitudes.cpu(), batch_first=True, enforce_sorted=False)
        _, estado = self.recurrente(empaquetado)
        h_n = estado[0] if self.tipo_celda == "LSTM" else estado
        if self.recurrente.bidirectional:
            representacion = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            representacion = h_n[-1]
        return self.salida(self.dropout(representacion))


def construir_tensores(textos, etiquetas, vocabulario):
    secuencias, longitudes = [], []
    for texto in textos:
        ids, longitud = vocabulario.texto_a_ids(texto, config.MAX_LONGITUD_CLASICO)
        secuencias.append(ids)
        longitudes.append(longitud)
    return TensorDataset(torch.tensor(secuencias, dtype=torch.long),
                         torch.tensor(longitudes, dtype=torch.long),
                         torch.tensor(etiquetas, dtype=torch.long))


def entrenar(tipo_celda, semilla):
    fijar_semilla(semilla)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo} | semilla: {semilla}")

    codificador, (Xtr, ytr), (Xva, yva), (Xte, yte) = data_loader.cargar_todo()
    vocabulario = preprocessing.VocabularioClasico().ajustar(Xtr)

    p = config.CLASICO
    dl_train = DataLoader(construir_tensores(Xtr, ytr, vocabulario),
                          batch_size=p["batch_size"], shuffle=True,
                          num_workers=4, pin_memory=True)
    dl_val = DataLoader(construir_tensores(Xva, yva, vocabulario),
                        batch_size=p["batch_size"],
                        num_workers=4, pin_memory=True)

    modelo = ClasificadorRecurrente(vocabulario.tamano, codificador.num_clases,
                                    tipo_celda).to(dispositivo)

    conteo = np.bincount(ytr, minlength=codificador.num_clases).astype(float)
    pesos = torch.tensor(
        np.where(conteo > 0, len(ytr) / (codificador.num_clases * np.maximum(conteo, 1)), 0.0),
        dtype=torch.float32).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=p["learning_rate"])

    carpeta_modelo = os.path.join(config.RUTA_MODELOS, tipo_celda.lower(), f"seed_{semilla}")
    os.makedirs(carpeta_modelo, exist_ok=True)
    ruta_mejor = os.path.join(carpeta_modelo, "modelo.pt")
    vocabulario.guardar(os.path.join(carpeta_modelo, "vocabulario_v6.json"))

    historial, mejor_f1, epocas_sin_mejora, epoca_detencion = [], 0.0, 0, 0

    for epoca in range(1, p["epocas_max"] + 1):
        epoca_detencion = epoca
        modelo.train()
        perdida_total = 0.0
        for x, longitudes, y in dl_train:
            x, longitudes, y = x.to(dispositivo), longitudes.to(dispositivo), y.to(dispositivo)
            optimizador.zero_grad()
            perdida = criterio(modelo(x, longitudes), y)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            optimizador.step()
            perdida_total += perdida.item()

        modelo.eval()
        predichos, reales, confianzas = [], [], []
        with torch.no_grad():
            for x, longitudes, y in dl_val:
                x, longitudes = x.to(dispositivo), longitudes.to(dispositivo)
                probs = torch.softmax(modelo(x, longitudes), dim=1)
                predichos.extend(probs.argmax(1).cpu().numpy())
                confianzas.extend(probs.max(1).values.cpu().numpy())
                reales.extend(y.numpy())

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
                print(f"Parada temprana en la época {epoca}.")
                break

    print(f"\nMejor F1 val: {mejor_f1:.4f}")
    modelo.load_state_dict(torch.load(ruta_mejor, map_location=dispositivo))
    return (modelo, vocabulario, codificador, (Xte, yte), dispositivo,
            historial, epoca_detencion)


def crear_funcion_predecir(modelo, vocabulario, dispositivo):
    def predecir(textos):
        modelo.eval()
        secuencias, longitudes = [], []
        for texto in textos:
            ids, longitud = vocabulario.texto_a_ids(texto, config.MAX_LONGITUD_CLASICO)
            secuencias.append(ids)
            longitudes.append(longitud)
        x = torch.tensor(secuencias, dtype=torch.long).to(dispositivo)
        lens = torch.tensor(longitudes, dtype=torch.long).to(dispositivo)
        with torch.no_grad():
            probabilidades = torch.softmax(modelo(x, lens), dim=1).cpu().numpy()
        return probabilidades.argmax(axis=1), probabilidades
    return predecir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--celda", required=True, choices=["RNN", "LSTM", "GRU"])
    parser.add_argument("--semilla", type=int, default=config.SEMILLA)
    args = parser.parse_args()

    (modelo, vocabulario, codificador, (Xte, yte), dispositivo,
     historial, epoca_detencion) = entrenar(args.celda, args.semilla)

    carpeta = os.path.join(config.RUTA_RESULTADOS, args.celda.lower(),
                           f"seed_{args.semilla}")
    os.makedirs(carpeta, exist_ok=True)

    resultados, predichos, _ = evaluate.evaluar_modelo(
        nombre_modelo=args.celda,
        funcion_predecir=crear_funcion_predecir(modelo, vocabulario, dispositivo),
        textos=Xte, etiquetas_reales=yte, codificador=codificador, familia="clasico")
    evaluate.guardar_resultados(resultados, predichos, yte, codificador, carpeta=carpeta)

    _, _, (Xva, yva), _ = data_loader.cargar_todo()
    evaluate.guardar_probabilidades(
        nombre_modelo=args.celda,
        funcion_predecir=crear_funcion_predecir(modelo, vocabulario, dispositivo),
        textos_val=Xva, y_val=yva, textos_test=Xte, y_test=yte,
        ruta_checkpoint=os.path.join(config.RUTA_MODELOS, args.celda.lower(),
                                     f"seed_{args.semilla}", "modelo.pt"),
        carpeta=carpeta)
    evaluate.diagnosticar_convergencia(
        nombre_modelo=args.celda, historial=historial,
        epoca_detencion=epoca_detencion,
        confianza_final=resultados["confianza_promedio"],
        epocas_max=config.CLASICO["epocas_max"], carpeta=carpeta)

    with open(os.path.join(carpeta, "seed.json"), "w", encoding="utf-8") as f:
        json.dump({"semilla": args.semilla, "celda": args.celda}, f, indent=2)


if __name__ == "__main__":
    main()
