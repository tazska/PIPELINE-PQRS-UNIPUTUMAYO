# -*- coding: utf-8 -*-
"""
evaluar_v6_completo.py — EVALUACIÓN UNIFICADA v6 (P8)
====================================================
Carga los 6 modelos × 3 semillas, evalúa en el test sintético y en las 523
PQRS reales anonimizadas (nunca vistas) y produce:

  * resultados_v6/evaluacion_v6.json
  * resultados_v6/tabla_modelos.csv
  * resultados_v6/real/{modelo}_metricas_reales.json
  * resultados_v6/informe_resultados.md

Incluye: media ± IC 95 % entre semillas, IC 95 % por bootstrap sobre lo real,
ECE (calibración), cobertura/precisión con umbral 0,6, brecha de dominio
ΔF1 = F1_sintético − F1_real y McNemar entre modelos (semilla 42).

Uso:
    python src/evaluar_v6_completo.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "pipeline" / "base_compartida"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_A_clasicos"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_B_transformers"))

import config  # noqa: E402
import preprocessing  # noqa: E402
import data_loader  # noqa: E402
from label_encoder import CodificadorOficinas  # noqa: E402

SEMILLAS = [42, 1337, 2026]
CLASICOS = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
TRANSFORMERS = {"distilbert": "DistilBERT", "distilbeto": "DistilBETO", "albeto": "ALBETO"}
UMBRAL = config.UMBRAL_CONFIANZA
N_BOOTSTRAP = 1000
RNG = np.random.default_rng(2026)


# ---------------------------------------------------------------------------
# Carga de modelos
# ---------------------------------------------------------------------------
def cargar_clasico(clave: str, semilla: int, n_clases: int, vocab_size: int,
                   dispositivo):
    from modelo_recurrente import ClasificadorRecurrente
    modelo = ClasificadorRecurrente(vocab_size, n_clases, CLASICOS[clave]).to(dispositivo)
    ruta = Path(config.RUTA_MODELOS) / clave / f"seed_{semilla}" / "modelo.pt"
    if not ruta.exists():
        return None
    modelo.load_state_dict(torch.load(ruta, map_location=dispositivo))
    modelo.eval()
    vocabulario = preprocessing.VocabularioClasico().cargar(
        str(ruta.parent / "vocabulario_v6.json"))
    return modelo, vocabulario


def cargar_transformer(clave: str, semilla: int, n_clases: int, dispositivo):
    from transformers import AutoModelForSequenceClassification
    from modelo_transformer import cargar_tokenizer
    ruta = Path(config.RUTA_MODELOS) / clave / f"seed_{semilla}" / "modelo.pt"
    if not ruta.exists():
        return None
    nombre_hf = config.MODELOS_HF[clave]
    modelo = AutoModelForSequenceClassification.from_pretrained(
        nombre_hf, num_labels=n_clases)
    modelo.load_state_dict(torch.load(ruta, map_location=dispositivo))
    modelo.to(dispositivo).eval()
    tokenizer = cargar_tokenizer(nombre_hf)
    return modelo, tokenizer


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
def predecir_clasico(modelo, vocabulario, textos, dispositivo):
    from modelo_recurrente import crear_funcion_predecir
    return crear_funcion_predecir(modelo, vocabulario, dispositivo)(textos)


def predecir_transformer(modelo, tokenizer, textos, dispositivo):
    from modelo_transformer import crear_funcion_predecir
    return crear_funcion_predecir(modelo, tokenizer, dispositivo)(textos)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def ece(confianzas, aciertos, n_bins=10):
    confianzas = np.asarray(confianzas, float)
    aciertos = np.asarray(aciertos, float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    n = len(confianzas)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confianzas > lo) & (confianzas <= hi) if i > 0 else (confianzas >= lo) & (confianzas <= hi)
        if m.sum() == 0:
            continue
        e += (m.sum() / n) * abs(aciertos[m].mean() - confianzas[m].mean())
    return float(e)


def metricas(y, pred, probs):
    acc = accuracy_score(y, pred)
    f1m = f1_score(y, pred, average="macro", zero_division=0)
    prem, recm, f1wm, _ = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0)
    conf = probs.max(axis=1)
    aciertos = (pred == y).astype(float)
    mask = conf >= UMBRAL
    cobertura = float(mask.mean())
    precision_auto = float(aciertos[mask].mean()) if mask.sum() else 0.0
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1m),
        "precision_weighted": float(prem),
        "recall_weighted": float(recm),
        "f1_weighted": float(f1wm),
        "ece": ece(conf, aciertos),
        "confianza_promedio": float(conf.mean()),
        "cobertura_automatica": cobertura,
        "precision_sobre_umbral": precision_auto,
    }


def bootstrap_ci(y, pred, textos_idx=None, metrica="f1_macro", n=N_BOOTSTRAP):
    y = np.asarray(y)
    pred = np.asarray(pred)
    n_m = len(y)
    valores = []
    for _ in range(n):
        idx = RNG.integers(0, n_m, n_m)
        if len(np.unique(y[idx])) < 2:
            continue
        if metrica == "f1_macro":
            valores.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
        else:
            valores.append(accuracy_score(y[idx], pred[idx]))
    if not valores:
        return [0.0, 0.0]
    return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]


def mcnemar(y, pred_a, pred_b):
    from scipy.stats import binomtest, chi2
    a_ok = (pred_a == y)
    b_ok = (pred_b == y)
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return {"b00": n01, "b10": n10, "p_value": 1.0, "metodo": "sin_discordancias"}
    if n01 + n10 < 25:
        p = binomtest(n01, n01 + n10, 0.5).pvalue
        metodo = "binomial_exacto"
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = chi2.sf(stat, 1)
        metodo = "chi2_con_correccion"
    return {"b00": n01, "b10": n10, "p_value": float(p), "metodo": metodo}


def resumen_semillas(filas):
    claves = ["accuracy", "f1_macro", "f1_weighted", "ece",
              "cobertura_automatica", "precision_sobre_umbral", "confianza_promedio"]
    out = {"n_semillas": len(filas)}
    for k in claves:
        v = np.array([f[k] for f in filas], float)
        out[k] = {
            "media": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "ic95": [float(v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v))),
                     float(v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(len(v)))]
            if len(v) > 1 else [float(v[0]), float(v[0])],
        }
    return out



def guardar_detalle_real(clave, nombre, real, y, pred, probs, codificador, salida):
    """Matriz de confusión, predicciones y curva cobertura-precisión en real."""
    carpeta = Path(salida) / "real" / clave
    carpeta.mkdir(parents=True, exist_ok=True)
    etiquetas = list(range(codificador.num_clases))
    nombres = codificador.nombres_clases

    matriz = confusion_matrix(y, pred, labels=etiquetas)
    pd.DataFrame(matriz, index=nombres, columns=nombres).to_csv(
        carpeta / "matriz_confusion.csv", encoding="utf-8-sig")

    conf = probs.max(axis=1)
    detalle = pd.DataFrame({
        "id": real["id"].values if "id" in real else range(len(y)),
        "clase_nombre": [codificador.id_a_oficina[int(i)] for i in y],
        "predicho": [codificador.id_a_oficina[int(i)] for i in pred],
        "confianza": conf,
        "acierto": (np.asarray(pred) == np.asarray(y)).astype(int),
    })
    detalle.to_csv(carpeta / "predicciones_reales.csv", index=False, encoding="utf-8-sig")

    conteo = np.bincount(y, minlength=codificador.num_clases)
    reporte = classification_report(
        y, pred, labels=etiquetas, target_names=nombres,
        output_dict=True, zero_division=0)
    for n in nombres:
        reporte[n]["n_real"] = int(conteo[nombres.index(n)])
        reporte[n]["reportable"] = bool(conteo[nombres.index(n)] >= 10)
    with open(carpeta / "reporte_por_clase.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)

    filas = []
    for umbral in np.arange(0.30, 0.96, 0.05):
        mask = conf >= umbral
        filas.append({
            "umbral": round(float(umbral), 2),
            "cobertura": float(mask.mean()),
            "precision": float(detalle["acierto"].values[mask].mean()) if mask.sum() else 0.0,
            "n_enrutadas": int(mask.sum()),
        })
    pd.DataFrame(filas).to_csv(carpeta / "curva_cobertura_precision.csv",
                               index=False, encoding="utf-8-sig")

    np.savez_compressed(carpeta / "probabilidades_real.npz",
                        probs=np.asarray(probs), y=np.asarray(y))



# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main():
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo}")

    codificador = CodificadorOficinas().ajustar(config.RUTA_TRAIN)
    n_clases = codificador.num_clases
    _, (Xtr, _), (Xva, _), (Xte, yte_syn) = data_loader.cargar_todo()
    vocabulario_global = preprocessing.VocabularioClasico().ajustar(Xtr)

    real = pd.read_csv(config.RUTA_TEST_REAL, encoding="utf-8-sig")
    X_real = [preprocessing.construir_texto_entrada(t, d)
              for t, d in zip(real[config.COL_TITULO], real[config.COL_DESCRIPCION])]
    y_real = np.array(codificador.transformar(real[config.COL_ETIQUETA].tolist()))

    salida = Path(config.RUTA_RESULTADOS)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "real").mkdir(exist_ok=True)

    todos = []
    preds_syn, preds_real = {}, {}
    for clave, nombre in {**CLASICOS, **TRANSFORMERS}.items():
        filas_syn, filas_real, confs = [], [], {}
        for semilla in SEMILLAS:
            if clave in CLASICOS:
                cargado = cargar_clasico(clave, semilla, n_clases,
                                         vocabulario_global.tamano, dispositivo)
                if cargado is None:
                    print(f"[falta] {clave} seed {semilla}")
                    continue
                modelo, aux = cargado
                ps, probs_syn = predecir_clasico(modelo, aux, Xte, dispositivo)
                _, probs_real = predecir_clasico(modelo, aux, X_real, dispositivo)
            else:
                cargado = cargar_transformer(clave, semilla, n_clases, dispositivo)
                if cargado is None:
                    print(f"[falta] {clave} seed {semilla}")
                    continue
                modelo, tok = cargado
                ps, probs_syn = predecir_transformer(modelo, tok, Xte, dispositivo)
                _, probs_real = predecir_transformer(modelo, tok, X_real, dispositivo)

            pr = probs_real.argmax(axis=1)
            m_syn = metricas(np.array(yte_syn), np.asarray(ps), np.asarray(probs_syn))
            m_real = metricas(y_real, pr, np.asarray(probs_real))
            filas_syn.append(m_syn)
            filas_real.append(m_real)
            confs[semilla] = {"ps": np.asarray(ps), "pr": pr,
                              "probs_real": np.asarray(probs_real),
                              "probs_syn": np.asarray(probs_syn)}
            print(f"{nombre} seed {semilla}: F1 macro syn={m_syn['f1_macro']:.4f} "
                  f"real={m_real['f1_macro']:.4f} acc_real={m_real['accuracy']:.4f}")

        if not filas_syn:
            continue
        if 42 in confs:
            preds_syn[clave] = confs[42]["ps"]
            preds_real[clave] = confs[42]["pr"]
            guardar_detalle_real(clave, nombre, real, y_real, confs[42]["pr"],
                                 confs[42]["probs_real"], codificador, salida)

        r_syn = resumen_semillas(filas_syn)
        r_real = resumen_semillas(filas_real)
        # IC bootstrap sobre la semilla 42 (predefinida, sin selección en test)
        base = confs.get(SEMILLAS[0])
        ic = {}
        if base is not None:
            ic = {
                "f1_macro_ic95_bootstrap": bootstrap_ci(y_real, base["pr"], metrica="f1_macro"),
                "accuracy_ic95_bootstrap": bootstrap_ci(y_real, base["pr"], metrica="accuracy"),
            }
        todos.append({
            "modelo": nombre,
            "clave": clave,
            "sintetico": r_syn,
            "real": r_real,
            "real_ic95_bootstrap": ic,
            "brecha_dominio_f1_macro": r_syn["f1_macro"]["media"] - r_real["f1_macro"]["media"],
            "semillas_corridas": [f for f in (42, 1337, 2026) if f in confs],
        })
        with open(salida / "real" / f"{clave}_metricas_reales.json", "w", encoding="utf-8") as f:
            json.dump({"modelo": nombre, "resumen": r_real, "por_semilla": filas_real,
                       "ic95_bootstrap": ic}, f, ensure_ascii=False, indent=2)

    # McNemar entre modelos (semilla 42)
    mcn = []
    claves = list(preds_real)
    for i in range(len(claves)):
        for j in range(i + 1, len(claves)):
            a, b = claves[i], claves[j]
            r = mcnemar(y_real, preds_real[a], preds_real[b])
            mcn.append({"modelo_a": TRANSFORMERS.get(a) or CLASICOS.get(a),
                        "modelo_b": TRANSFORMERS.get(b) or CLASICOS.get(b), **r})

    # Tabla plana
    filas = []
    for t in todos:
        filas.append({
            "modelo": t["modelo"],
            "f1_macro_sintetico": t["sintetico"]["f1_macro"]["media"],
            "f1_macro_sintetico_ic95": t["sintetico"]["f1_macro"]["ic95"],
            "f1_macro_real": t["real"]["f1_macro"]["media"],
            "f1_macro_real_ic95": t["real"]["f1_macro"]["ic95"],
            "accuracy_real": t["real"]["accuracy"]["media"],
            "accuracy_real_ic95_bootstrap": t["real_ic95_bootstrap"].get("accuracy_ic95_bootstrap"),
            "f1_macro_real_ic95_bootstrap": t["real_ic95_bootstrap"].get("f1_macro_ic95_bootstrap"),
            "ece": t["real"]["ece"]["media"],
            "cobertura_auto": t["real"]["cobertura_automatica"]["media"],
            "precision_umbral": t["real"]["precision_sobre_umbral"]["media"],
            "brecha_dominio_f1_macro": t["brecha_dominio_f1_macro"],
        })
    tabla = pd.DataFrame(filas).sort_values("f1_macro_real", ascending=False)
    tabla.to_csv(salida / "tabla_modelos.csv", index=False, encoding="utf-8-sig")

    with open(salida / "evaluacion_v6.json", "w", encoding="utf-8") as f:
        json.dump({"modelos": todos, "mcnemar": mcn}, f, ensure_ascii=False, indent=2)

    # Informe markdown
    lineas = [
        "# Informe de resultados v6",
        "",
        f"Umbral de revisión: {UMBRAL}. Semillas: {SEMILLAS}. "
        f"IC 95 % entre semillas ±1,96·s/√n; IC real por bootstrap ({N_BOOTSTRAP} remuestreos).",
        "",
        "## Tabla comparativa",
        "",
        tabla.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Brecha de dominio",
        "",
        "ΔF1 = F1_sintético − F1_real. Un valor alto indica que el sintético no "
        "representa el dominio real.",
        "",
        "## McNemar (semilla 42, α=0,05)",
        "",
    ]
    for r in mcn:
        lineas.append(f"- {r['modelo_a']} vs {r['modelo_b']}: p={r['p_value']:.4f} "
                      f"({r['metodo']}; b01={r['b00']}, b10={r['b10']})")
    lineas += [
        "",
        "## Reglas de honestidad (plan §8)",
        "",
        "- El corpus real nunca participó en generación, ajuste ni selección.",
        "- La métrica principal predefinida es macro-F1 sobre lo real.",
        "- Las clases con n<10 en lo real no se reportan individualmente.",
        "- Se publica la matriz de confusión completa en `resultados_v6/`.",
        "- Baseline mayoritario real (Rectoría) ≈ 0,147.",
    ]
    (salida / "informe_resultados.md").write_text("\n".join(lineas), encoding="utf-8")
    print(f"[OK] Resultados en {salida}")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
