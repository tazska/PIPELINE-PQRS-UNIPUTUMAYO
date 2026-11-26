# -*- coding: utf-8 -*-
"""
evaluar_v6_corregido.py — EVALUACIÓN UNIFICADA v6, versión corregida
====================================================================
Basado en evaluar_v6_completo.py (Leyder). Mismos modelos, mismos datos,
mismas métricas. Cambios (marcados con # [CORRECCIÓN n]):

  1. F1 macro en lo real se promedia sobre las clases con casos reales (29),
     igual para todos los modelos. Se conserva también el valor "unión"
     (comportamiento anterior) como f1_macro_union, por transparencia.
  2. IC 95 % entre semillas con t de Student (n = 3 → t = 4,303), no 1,96.
  3. IC bootstrap de la MEDIA de las 3 semillas (mismos índices remuestreados
     para las 3), coherente con el valor puntual que se reporta.
  4. Se guardan predicciones y probabilidades reales de las 3 semillas.
  5. McNemar con corrección de Holm (15 comparaciones) y repetido por semilla.
  6. Nueva métrica: PQRS reales enviadas a clases sin casos reales.
  7. Línea base mayoritaria reportada como accuracy y como F1 macro.

No sobrescribe nada: escribe en resultados_v6_corregido/.

Uso (desde la raíz del proyecto):
    python src/evaluar_v6_corregido.py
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


def metricas(y, pred, probs, etiquetas_f1=None, clases_sin_datos=None):
    acc = accuracy_score(y, pred)
    # [CORRECCIÓN 1] promedio sobre un conjunto fijo de clases, igual para todos
    f1m = f1_score(y, pred, labels=etiquetas_f1, average="macro", zero_division=0)
    f1_union = f1_score(y, pred, average="macro", zero_division=0)
    prem, recm, f1wm, _ = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0)
    conf = probs.max(axis=1)
    aciertos = (pred == y).astype(float)
    mask = conf >= UMBRAL
    cobertura = float(mask.mean())
    precision_auto = float(aciertos[mask].mean()) if mask.sum() else 0.0
    # [CORRECCIÓN 6] envíos a oficinas sin casos reales
    n_sin_datos = int(np.isin(pred, list(clases_sin_datos)).sum()) if clases_sin_datos else 0
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1m),
        "f1_macro_union": float(f1_union),
        "n_clases_f1": int(len(etiquetas_f1)) if etiquetas_f1 is not None
        else int(len(np.union1d(y, pred))),
        "n_pred_clases_sin_datos": n_sin_datos,
        "pct_pred_clases_sin_datos": n_sin_datos / len(y),
        "precision_weighted": float(prem),
        "recall_weighted": float(recm),
        "f1_weighted": float(f1wm),
        "ece": ece(conf, aciertos),
        "confianza_promedio": float(conf.mean()),
        "cobertura_automatica": cobertura,
        "precision_sobre_umbral": precision_auto,
    }


def bootstrap_ci(y, preds, etiquetas_f1=None, metrica="f1_macro", n=N_BOOTSTRAP):
    """[CORRECCIÓN 3] IC bootstrap de la media entre semillas.

    `preds` es una lista con las predicciones de cada semilla. En cada
    remuestreo se usan los MISMOS índices para todas las semillas y se
    promedia la métrica, de modo que el IC corresponde al valor puntual
    reportado (media de semillas).
    """
    y = np.asarray(y)
    preds = [np.asarray(p) for p in preds]
    n_m = len(y)
    valores = []
    for _ in range(n):
        idx = RNG.integers(0, n_m, n_m)
        if len(np.unique(y[idx])) < 2:
            continue
        if metrica == "f1_macro":
            v = [f1_score(y[idx], p[idx], labels=etiquetas_f1, average="macro",
                          zero_division=0) for p in preds]
        else:
            v = [accuracy_score(y[idx], p[idx]) for p in preds]
        valores.append(float(np.mean(v)))
    if not valores:
        return [0.0, 0.0]
    return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]


def holm(pvalores):
    """[CORRECCIÓN 5] p ajustados por Holm-Bonferroni."""
    p = np.asarray(pvalores, float)
    m = len(p)
    orden = np.argsort(p)
    ajustados = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajustados[i] = acumulado
    return ajustados.tolist()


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
    from scipy.stats import t as t_student
    claves = claves + [k for k in ("f1_macro_union", "pct_pred_clases_sin_datos")
                       if filas and k in filas[0]]
    out = {"n_semillas": len(filas)}
    for k in claves:
        v = np.array([f[k] for f in filas], float)
        if len(v) > 1:
            # [CORRECCIÓN 2] t de Student con n-1 grados de libertad
            margen = t_student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ic = [float(v.mean() - margen), float(v.mean() + margen)]
        else:
            ic = [float(v[0]), float(v[0])]
        out[k] = {
            "media": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "ic95": ic,
        }
    return out



def guardar_detalle_real(clave, nombre, real, y, pred, probs, codificador, salida,
                         semilla=None):
    """Matriz de confusión, predicciones y curva cobertura-precisión en real.

    [CORRECCIÓN 4] si se da `semilla`, guarda en real/<clave>/seed_<n>/.
    """
    carpeta = Path(salida) / "real" / clave
    if semilla is not None:
        carpeta = carpeta / f"seed_{semilla}"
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

    # No sobrescribir los resultados originales
    salida = Path(config.RUTA_RESULTADOS + "_corregido")
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "real").mkdir(exist_ok=True)

    # [CORRECCIÓN 1 y 6] clases con y sin casos reales
    todas_clases = list(range(n_clases))
    clases_reales = sorted(int(c) for c in np.unique(y_real))
    clases_sin_datos = sorted(set(todas_clases) - set(clases_reales))
    print(f"Clases con casos reales: {len(clases_reales)}; sin casos: "
          f"{[codificador.id_a_oficina[c] for c in clases_sin_datos]}")

    # [CORRECCIÓN 7] línea base mayoritaria (clase más frecuente en lo real)
    mayoritaria = int(np.bincount(y_real).argmax())
    pred_may = np.full_like(y_real, mayoritaria)
    linea_base = {
        "clase": codificador.id_a_oficina[mayoritaria],
        "accuracy": float(accuracy_score(y_real, pred_may)),
        "f1_macro": float(f1_score(y_real, pred_may, labels=clases_reales,
                                   average="macro", zero_division=0)),
    }

    todos = []
    preds_syn, preds_real = {}, {}
    preds_real_semillas = {}  # [CORRECCIÓN 5] McNemar por semilla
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
            m_syn = metricas(np.array(yte_syn), np.asarray(ps), np.asarray(probs_syn),
                             etiquetas_f1=todas_clases)
            m_real = metricas(y_real, pr, np.asarray(probs_real),
                              etiquetas_f1=clases_reales,
                              clases_sin_datos=clases_sin_datos)
            # [CORRECCIÓN 4] guardar detalle real de cada semilla
            guardar_detalle_real(clave, nombre, real, y_real, pr,
                                 np.asarray(probs_real), codificador, salida,
                                 semilla=semilla)
            preds_real_semillas.setdefault(semilla, {})[clave] = pr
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
            # copia de la semilla 42 en real/<clave>/ (compatibilidad con v6)
            guardar_detalle_real(clave, nombre, real, y_real, confs[42]["pr"],
                                 confs[42]["probs_real"], codificador, salida)

        r_syn = resumen_semillas(filas_syn)
        r_real = resumen_semillas(filas_real)
        # [CORRECCIÓN 3] IC bootstrap de la media de las semillas disponibles
        lista_preds = [confs[s]["pr"] for s in SEMILLAS if s in confs]
        ic = {
            "f1_macro_ic95_bootstrap": bootstrap_ci(y_real, lista_preds,
                                                    etiquetas_f1=clases_reales,
                                                    metrica="f1_macro"),
            "accuracy_ic95_bootstrap": bootstrap_ci(y_real, lista_preds,
                                                    metrica="accuracy"),
            "nota": f"media de {len(lista_preds)} semillas, mismos índices remuestreados",
        }
        todos.append({
            "modelo": nombre,
            "clave": clave,
            "sintetico": r_syn,
            "real": r_real,
            "real_ic95_bootstrap": ic,
            "brecha_dominio_f1_macro": r_syn["f1_macro"]["media"] - r_real["f1_macro"]["media"],
            "semillas_corridas": [f for f in SEMILLAS if f in confs],
        })
        with open(salida / "real" / f"{clave}_metricas_reales.json", "w", encoding="utf-8") as f:
            json.dump({"modelo": nombre, "resumen": r_real, "por_semilla": filas_real,
                       "ic95_bootstrap": ic}, f, ensure_ascii=False, indent=2)

    # [CORRECCIÓN 5] McNemar por semilla con ajuste de Holm (15 comparaciones)
    nombre_de = {**CLASICOS, **TRANSFORMERS}
    mcn_por_semilla = {}
    for semilla, preds in preds_real_semillas.items():
        claves = list(preds)
        filas_mcn = []
        for i in range(len(claves)):
            for j in range(i + 1, len(claves)):
                a, b = claves[i], claves[j]
                r = mcnemar(y_real, preds[a], preds[b])
                filas_mcn.append({"modelo_a": nombre_de[a], "modelo_b": nombre_de[b], **r})
        ajustados = holm([r["p_value"] for r in filas_mcn])
        for r, pa in zip(filas_mcn, ajustados):
            r["p_holm"] = pa
            r["significativo_holm"] = bool(pa < 0.05)
        mcn_por_semilla[str(semilla)] = filas_mcn
    mcn = mcn_por_semilla.get("42", [])
    # en cuántas semillas cada par es significativo tras Holm
    consenso = {}
    for filas_mcn in mcn_por_semilla.values():
        for r in filas_mcn:
            k = f"{r['modelo_a']} vs {r['modelo_b']}"
            consenso[k] = consenso.get(k, 0) + int(r["significativo_holm"])

    # Tabla plana
    filas = []
    for t in todos:
        filas.append({
            "modelo": t["modelo"],
            "f1_macro_sintetico": t["sintetico"]["f1_macro"]["media"],
            "f1_macro_sintetico_ic95_t": t["sintetico"]["f1_macro"]["ic95"],
            "f1_macro_real_29": t["real"]["f1_macro"]["media"],
            "f1_macro_real_ic95_t": t["real"]["f1_macro"]["ic95"],
            "f1_macro_real_ic95_bootstrap": t["real_ic95_bootstrap"]["f1_macro_ic95_bootstrap"],
            "f1_macro_real_union": t["real"]["f1_macro_union"]["media"],
            "accuracy_real": t["real"]["accuracy"]["media"],
            "accuracy_real_ic95_bootstrap": t["real_ic95_bootstrap"]["accuracy_ic95_bootstrap"],
            "ece": t["real"]["ece"]["media"],
            "cobertura_auto": t["real"]["cobertura_automatica"]["media"],
            "precision_umbral": t["real"]["precision_sobre_umbral"]["media"],
            "pct_pred_clases_sin_datos": t["real"]["pct_pred_clases_sin_datos"]["media"],
            "brecha_dominio_f1_macro": t["brecha_dominio_f1_macro"],
        })
    tabla = pd.DataFrame(filas).sort_values("f1_macro_real_29", ascending=False)
    tabla.to_csv(salida / "tabla_modelos.csv", index=False, encoding="utf-8-sig")

    with open(salida / "evaluacion_v6.json", "w", encoding="utf-8") as f:
        json.dump({"modelos": todos,
                   "clases_reales": [codificador.id_a_oficina[c] for c in clases_reales],
                   "clases_sin_datos_reales": [codificador.id_a_oficina[c] for c in clases_sin_datos],
                   "linea_base_mayoritaria": linea_base,
                   "mcnemar": mcn,
                   "mcnemar_por_semilla": mcn_por_semilla,
                   "mcnemar_semillas_significativas_holm": consenso},
                  f, ensure_ascii=False, indent=2)

    # Informe markdown
    lineas = [
        "# Informe de resultados v6 (corregido)",
        "",
        f"Umbral de revisión: {UMBRAL}. Semillas: {SEMILLAS}. "
        "IC 95 % entre semillas con t de Student (n-1 gl). "
        f"IC real por bootstrap ({N_BOOTSTRAP} remuestreos) de la media de las semillas.",
        "",
        f"F1 macro real promediado sobre las {len(clases_reales)} clases con casos reales. "
        f"Clases sin casos reales (solo validadas en sintético): "
        f"{', '.join(codificador.id_a_oficina[c] for c in clases_sin_datos)}.",
        "",
        f"Línea base mayoritaria ({linea_base['clase']}): accuracy "
        f"{linea_base['accuracy']:.4f}; F1 macro {linea_base['f1_macro']:.4f}.",
        "",
        "## Tabla comparativa",
        "",
        tabla.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Brecha de dominio",
        "",
        "ΔF1 = F1_sintético (35 clases) − F1_real (clases con casos reales).",
        "",
        "## McNemar (α = 0,05, ajuste de Holm sobre 15 pares)",
        "",
        "Semilla 42; entre paréntesis, en cuántas de las 3 semillas el par es "
        "significativo tras Holm.",
        "",
    ]
    for r in mcn:
        k = f"{r['modelo_a']} vs {r['modelo_b']}"
        lineas.append(f"- {k}: p={r['p_value']:.4f}, p_Holm={r['p_holm']:.4f} "
                      f"({r['metodo']}; b01={r['b00']}, b10={r['b10']}) "
                      f"[{consenso.get(k, 0)}/{len(mcn_por_semilla)}]")
    lineas += [
        "",
        "## Reglas de honestidad (plan §8)",
        "",
        "- El corpus real nunca participó en generación, ajuste ni selección.",
        "- La métrica principal predefinida es macro-F1 sobre lo real.",
        "- Las clases con n<10 en lo real no se reportan individualmente.",
        "- Se publica la matriz de confusión completa de cada semilla.",
    ]
    (salida / "informe_resultados.md").write_text("\n".join(lineas), encoding="utf-8")
    print(f"[OK] Resultados en {salida}")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
