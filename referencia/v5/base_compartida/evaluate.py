# -*- coding: utf-8 -*-
"""
evaluate.py — EVALUACIÓN UNIFICADA DE LOS 6 MODELOS
====================================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

Este es el archivo MÁS crítico del reparto de trabajo: si cada persona calcula
las métricas a su manera, la tabla comparativa del Objetivo 4 no es válida y
hay que repetir todo.

Cada modelo, sin importar quién lo entrene, debe:
  1. Implementar la interfaz `predecir(textos) -> (ids, probabilidades)`
     definida en el Objetivo 2.
  2. Llamar a `evaluar_modelo(...)` de este archivo.
  3. Guardar el JSON de resultados con `guardar_resultados(...)`.

Nadie calcula accuracy ni F1 por su cuenta.
"""
import json
import os
import time

import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

import config


def diagnosticar_convergencia(nombre_modelo, historial, epoca_detencion,
                              confianza_final, epocas_max, carpeta=None):
    """
    Determina si el modelo terminó de entrenar o quedó corto, y lo deja por escrito.

    Por qué existe: un modelo a medio entrenar puede alcanzar un accuracy
    aparentemente razonable y aun así repartir la probabilidad entre muchas clases
    sin decidirse por ninguna. Si eso no se detecta, se documentan como conclusiones
    unas diferencias entre modelos que en realidad solo reflejan cuánto alcanzó a
    entrenar cada uno.

    Tres señales se revisan:

      1. Confianza final. Por debajo de CONFIANZA_MINIMA_ESPERADA el modelo no se
         compromete con sus predicciones.
      2. Agotamiento del presupuesto. Si se detuvo por llegar al máximo de épocas
         en lugar de por parada temprana, probablemente le faltaba entrenamiento.
      3. Tendencia final. Si la métrica de validación seguía subiendo en las
         últimas épocas, el modelo todavía estaba aprendiendo cuando se detuvo.

    Devuelve un diccionario con el veredicto y lo guarda junto a las métricas.
    """
    import os as _os

    f1_val = [h["f1_val"] for h in historial]
    epocas_corridas = len(historial)

    # Dos formas de terminar: por parada temprana (el modelo dejó de mejorar) o
    # por agotar el presupuesto de épocas. Solo la segunda es sospechosa.
    agoto_presupuesto = epoca_detencion >= epocas_max

    alertas = []

    if confianza_final < config.CONFIANZA_MINIMA_ESPERADA:
        alertas.append(
            f"Confianza promedio de {confianza_final:.3f}, por debajo del mínimo "
            f"esperado ({config.CONFIANZA_MINIMA_ESPERADA}). El modelo no se está "
            f"comprometiendo con sus predicciones.")

    if agoto_presupuesto:
        alertas.append(
            f"El entrenamiento se detuvo por agotar las {epocas_max} épocas "
            f"disponibles, no por parada temprana. Probablemente admite más "
            f"entrenamiento.")

        # La tendencia solo se evalúa si se agotó el presupuesto: si actuó la
        # parada temprana, el modelo ya había dejado de mejorar por definición.
        # El umbral de 0.03 contempla el ruido natural de un conjunto de
        # validación pequeño, donde un solo caso mueve el F1 casi dos puntos.
        tercio = max(2, epocas_corridas // 3)
        if (epocas_corridas >= 6 and
                np.mean(f1_val[-tercio:]) >
                np.mean(f1_val[-2 * tercio:-tercio]) + 0.03):
            alertas.append(
                "Además, el F1 de validación seguía subiendo en las últimas "
                "épocas: el modelo aún estaba aprendiendo cuando se detuvo.")

    convergio = len(alertas) == 0

    diagnostico = {
        "modelo": nombre_modelo,
        "convergio": convergio,
        "epocas_corridas": epocas_corridas,
        "epoca_detencion": epoca_detencion,
        "mejor_f1_val": float(max(f1_val)) if f1_val else 0.0,
        "epoca_mejor_f1": int(np.argmax(f1_val) + 1) if f1_val else 0,
        "confianza_final": float(confianza_final),
        "alertas": alertas,
        "historial": historial,
    }

    print(f"\n{'-' * 62}")
    if convergio:
        print(f"DIAGNÓSTICO: {nombre_modelo} entrenó hasta converger.")
        print(f"  Mejor F1 de validación: {diagnostico['mejor_f1_val']:.4f} "
              f"(época {diagnostico['epoca_mejor_f1']} de {epocas_corridas})")
        print(f"  Confianza promedio: {confianza_final:.3f}")
    else:
        print(f"DIAGNÓSTICO: {nombre_modelo} NO terminó de entrenar.")
        for a in alertas:
            print(f"  - {a}")
        print("  No documentes estos resultados como conclusión: vuelve a entrenar "
              "con más épocas antes de compararlo con los demás modelos.")
    print(f"{'-' * 62}")

    carpeta = carpeta or config.RUTA_RESULTADOS
    _os.makedirs(carpeta, exist_ok=True)
    nombre = nombre_modelo.lower().replace(" ", "_")
    with open(f"{carpeta}/{nombre}_historial.json", "w", encoding="utf-8") as f:
        json.dump(diagnostico, f, ensure_ascii=False, indent=2)

    return diagnostico


def evaluar_modelo(nombre_modelo, funcion_predecir, textos, etiquetas_reales,
                   codificador, familia="clasico"):
    """
    Evalúa un modelo y devuelve el diccionario de métricas del Objetivo 4.

    Parámetros
    ----------
    nombre_modelo : str
        'RNN', 'LSTM', 'GRU', 'DistilBERT', 'DistilBETO' o 'ALBETO'.
    funcion_predecir : callable
        Recibe una lista de textos y devuelve (ids_predichos, probabilidades).
        `probabilidades` es un array (n_muestras, n_clases) que suma 1 por fila.
        Esta es la interfaz común definida en el Objetivo 2.
    textos : list[str]
        Textos del conjunto de prueba, ya construidos con
        preprocessing.construir_texto_entrada().
    etiquetas_reales : list[int]
        Ids verdaderos, codificados con CodificadorOficinas.
    codificador : CodificadorOficinas
        Para traducir ids a nombres de oficina en el reporte.
    familia : str
        'clasico' o 'transformer'. Solo informativo, para la tabla final.
    """
    print(f"\n{'='*62}\nEVALUANDO: {nombre_modelo}\n{'='*62}")

    # --- Tiempo de inferencia -------------------------------------------------
    # Se mide sobre el conjunto completo y se reporta el promedio por solicitud,
    # que es el indicador exigido por la propuesta (< 2 segundos por solicitud).
    inicio = time.perf_counter()
    ids_predichos, probabilidades = funcion_predecir(textos)
    duracion_total = time.perf_counter() - inicio

    ids_predichos = np.asarray(ids_predichos)
    probabilidades = np.asarray(probabilidades)
    etiquetas_reales = np.asarray(etiquetas_reales)

    tiempo_por_solicitud_ms = (duracion_total / len(textos)) * 1000

    # --- Métricas de clasificación -------------------------------------------
    accuracy = accuracy_score(etiquetas_reales, ids_predichos)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        etiquetas_reales, ids_predichos, average="weighted", zero_division=0)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        etiquetas_reales, ids_predichos, average="macro", zero_division=0)

    # --- Tasa de enrutamiento correcto ---------------------------------------
    # Definida en la propuesta como el porcentaje de solicitudes dirigidas a la
    # dependencia correcta sobre el total procesado. Con clasificación plana
    # coincide numéricamente con accuracy, pero se reporta aparte porque es el
    # indicador que entiende la institución.
    tasa_enrutamiento_correcto = accuracy

    # --- Cobertura bajo el umbral de confianza (Objetivo 2) ------------------
    confianza_maxima = probabilidades.max(axis=1)
    sobre_umbral = confianza_maxima >= config.UMBRAL_CONFIANZA
    cobertura_automatica = float(sobre_umbral.mean())
    accuracy_sobre_umbral = (
        float(accuracy_score(etiquetas_reales[sobre_umbral],
                             ids_predichos[sobre_umbral]))
        if sobre_umbral.sum() > 0 else 0.0
    )

    # --- Top-3 (interfaz del Objetivo 2) -------------------------------------
    k = min(3, probabilidades.shape[1])
    top_k = np.argsort(-probabilidades, axis=1)[:, :k]
    accuracy_top3 = float(
        np.mean([real in fila for real, fila in zip(etiquetas_reales, top_k)]))

    resultados = {
        "modelo": nombre_modelo,
        "familia": familia,
        "n_muestras_evaluadas": int(len(textos)),
        "n_clases": int(codificador.num_clases),
        "accuracy": float(accuracy),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "f1_macro": float(f1_macro),
        "accuracy_top3": accuracy_top3,
        "tasa_enrutamiento_correcto": float(tasa_enrutamiento_correcto),
        "tiempo_inferencia_ms_por_solicitud": float(tiempo_por_solicitud_ms),
        "tiempo_total_segundos": float(duracion_total),
        "umbral_confianza": config.UMBRAL_CONFIANZA,
        "cobertura_automatica": cobertura_automatica,
        "accuracy_sobre_umbral": accuracy_sobre_umbral,
        "confianza_promedio": float(confianza_maxima.mean()),
    }

    print(f"Accuracy                : {accuracy:.4f}")
    print(f"F1 ponderado            : {f1_w:.4f}")
    print(f"F1 macro                : {f1_macro:.4f}")
    print(f"Accuracy top-3          : {accuracy_top3:.4f}")
    print(f"Tiempo por solicitud    : {tiempo_por_solicitud_ms:.2f} ms")
    print(f"Cobertura automática    : {cobertura_automatica:.1%} "
          f"(umbral {config.UMBRAL_CONFIANZA})")
    print(f"Accuracy sobre umbral   : {accuracy_sobre_umbral:.4f}")

    return resultados, ids_predichos, probabilidades


def guardar_resultados(resultados, ids_predichos, etiquetas_reales,
                       codificador, carpeta=None):
    """Guarda métricas, reporte por clase y matriz de confusión."""
    carpeta = carpeta or config.RUTA_RESULTADOS
    os.makedirs(carpeta, exist_ok=True)
    nombre = resultados["modelo"].lower().replace(" ", "_")

    with open(f"{carpeta}/{nombre}_metricas.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    # Reporte por clase: identifica qué oficinas concentran los errores,
    # insumo directo del análisis del Objetivo 4.
    etiquetas_presentes = sorted(set(np.asarray(etiquetas_reales).tolist())
                                 | set(np.asarray(ids_predichos).tolist()))
    reporte = classification_report(
        etiquetas_reales, ids_predichos,
        labels=etiquetas_presentes,
        target_names=[codificador.id_a_oficina[i] for i in etiquetas_presentes],
        zero_division=0, output_dict=True)
    with open(f"{carpeta}/{nombre}_reporte_por_clase.json", "w",
              encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)

    matriz = confusion_matrix(etiquetas_reales, ids_predichos,
                              labels=list(range(codificador.num_clases)))
    np.savetxt(f"{carpeta}/{nombre}_matriz_confusion.csv", matriz,
               delimiter=",", fmt="%d")

    print(f"[OK] Resultados de {resultados['modelo']} guardados en {carpeta}/")


def consolidar_tabla_comparativa(carpeta=None):
    """
    Une los JSON de los 6 modelos en una sola tabla.

    Se ejecuta al final, cuando ambas personas han subido sus resultados.
    Es la tabla que alimenta directamente el Objetivo 4.
    """
    import pandas as pd
    carpeta = carpeta or config.RUTA_RESULTADOS

    filas = []
    for archivo in sorted(os.listdir(carpeta)):
        if archivo.endswith("_metricas.json"):
            with open(f"{carpeta}/{archivo}", encoding="utf-8") as f:
                filas.append(json.load(f))

    if not filas:
        print(f"No se encontraron métricas en {carpeta}/")
        return None

    df = pd.DataFrame(filas)
    columnas = ["modelo", "familia", "accuracy", "f1_weighted", "f1_macro",
                "accuracy_top3", "tiempo_inferencia_ms_por_solicitud",
                "cobertura_automatica", "accuracy_sobre_umbral"]
    df = df[[c for c in columnas if c in df.columns]]
    df = df.sort_values("f1_weighted", ascending=False)

    df.to_csv(f"{carpeta}/tabla_comparativa.csv", index=False,
              encoding="utf-8-sig")
    print(f"\nTabla comparativa ({len(df)} modelos):")
    print(df.to_string(index=False))
    print(f"\nGuardada en {carpeta}/tabla_comparativa.csv")

    if len(df) < 6:
        print(f"\n[AVISO] Faltan {6 - len(df)} modelos por evaluar.")
    return df


if __name__ == "__main__":
    consolidar_tabla_comparativa()


# =============================================================================
# Insumos para el Objetivo 4: probabilidades por caso y tamaño real en disco
# =============================================================================
def guardar_probabilidades(nombre_modelo, funcion_predecir, textos_val, y_val,
                           textos_test, y_test, ruta_checkpoint, carpeta=None):
    """
    Guarda las probabilidades de cada caso de validación y prueba, y el tamaño
    en disco del checkpoint. Sin las probabilidades por caso no es posible
    calibrar el umbral de confianza después de entrenar (en la corrida v3 esto
    impidió calibrar los transformers).
    """
    carpeta = carpeta or config.RUTA_RESULTADOS
    os.makedirs(carpeta, exist_ok=True)
    _, probs_val = funcion_predecir(list(textos_val))
    _, probs_test = funcion_predecir(list(textos_test))
    clave = nombre_modelo.lower()
    np.savez_compressed(os.path.join(carpeta, f"{clave}_probabilidades.npz"),
                        probs_val=probs_val, y_val=np.asarray(y_val),
                        probs_test=probs_test, y_test=np.asarray(y_test))
    tam = os.path.getsize(ruta_checkpoint) if os.path.exists(ruta_checkpoint) else None
    with open(os.path.join(carpeta, f"{clave}_tamano.json"), "w", encoding="utf-8") as f:
        json.dump({"modelo": nombre_modelo, "bytes": tam,
                   "megabytes": round(tam / 1048576, 2) if tam else None}, f, indent=2)
    print(f"[OK] Probabilidades y tamaño de {nombre_modelo} guardados "
          f"({round(tam / 1048576, 2) if tam else '?'} MB).")
