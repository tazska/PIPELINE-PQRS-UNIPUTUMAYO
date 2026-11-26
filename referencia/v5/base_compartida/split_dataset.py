# -*- coding: utf-8 -*-
"""
split_dataset.py — TAREA 0 (CONJUNTA, ANTES DE REPARTIR EL TRABAJO)
====================================================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

PROBLEMA QUE RESUELVE
---------------------
La partición v2 (train_v2/val_v2/test_v2) se estratificó por 'tipo_pqrs', pero
la variable que el pipeline realmente predice es 'oficina_responsable'. Eso dejó:

  - 13 de 41 oficinas con menos de 5 ejemplos de entrenamiento
  - 1 oficina con un único ejemplo de entrenamiento
  - 16 de 41 oficinas sin ningún registro en el conjunto de prueba

Consecuencia: el F1-macro saldría artificialmente bajo para TODOS los modelos,
no por su arquitectura sino por la partición. La comparación del Objetivo 4
mediría el defecto de la partición, no el desempeño de los modelos.

QUÉ HACE ESTE SCRIPT
--------------------
1. Estratifica por 'oficina_responsable' (la variable objetivo real).
2. Agrupa en la clase "OTRAS_DEPENDENCIAS" las oficinas con menos de
   MIN_EJEMPLOS_POR_CLASE registros totales, que no admiten entrenamiento ni
   evaluación estadísticamente defendible con este volumen de datos.
3. Genera train_v3 / val_v3 / test_v3 y un reporte de la decisión para citar
   en el documento del Objetivo 3.

La agrupación NO oculta datos: cada registro sigue en el dataset, solo cambia su
etiqueta a una clase agregada. El reporte deja constancia de qué oficinas se
agruparon, para documentarlo como limitación de alcance.
"""
import json
import pandas as pd
from sklearn.model_selection import train_test_split

SEMILLA = 42
MIN_EJEMPLOS_POR_CLASE = 8   # mínimo para repartir ~6 train / 1 val / 1 test
CLASE_AGREGADA = "OTRAS_DEPENDENCIAS"
COL_OBJETIVO = "oficina_responsable"


def construir_particion(ruta_dataset_completo, carpeta_salida="."):
    df = pd.read_csv(ruta_dataset_completo, encoding="utf-8-sig")
    print(f"Dataset completo: {len(df)} registros, "
          f"{df[COL_OBJETIVO].nunique()} oficinas\n")

    conteo = df[COL_OBJETIVO].value_counts()
    oficinas_raras = sorted(conteo[conteo < MIN_EJEMPLOS_POR_CLASE].index.tolist())
    oficinas_conservadas = sorted(conteo[conteo >= MIN_EJEMPLOS_POR_CLASE].index.tolist())

    print(f"Oficinas con >= {MIN_EJEMPLOS_POR_CLASE} ejemplos (clase propia): "
          f"{len(oficinas_conservadas)}")
    print(f"Oficinas con <  {MIN_EJEMPLOS_POR_CLASE} ejemplos (agrupadas en "
          f"'{CLASE_AGREGADA}'): {len(oficinas_raras)}")
    print(f"  Registros afectados por la agrupación: "
          f"{df[COL_OBJETIVO].isin(oficinas_raras).sum()}\n")

    # Etiqueta final: oficina propia, o clase agregada si es poco frecuente
    df["etiqueta"] = df[COL_OBJETIVO].where(
        ~df[COL_OBJETIVO].isin(oficinas_raras), CLASE_AGREGADA)

    n_clases = df["etiqueta"].nunique()
    print(f"Clases finales del clasificador: {n_clases}")

    # Partición 80/10/10 estratificada por la etiqueta final
    train, temp = train_test_split(
        df, test_size=0.20, random_state=SEMILLA, stratify=df["etiqueta"])
    val, test = train_test_split(
        temp, test_size=0.50, random_state=SEMILLA, stratify=temp["etiqueta"])

    print(f"\nTrain: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print(f"Clases presentes -> train: {train['etiqueta'].nunique()}, "
          f"val: {val['etiqueta'].nunique()}, test: {test['etiqueta'].nunique()}")

    for nombre, parte in [("train", train), ("val", val), ("test", test)]:
        parte.to_csv(f"{carpeta_salida}/{nombre}_v3.csv",
                     index=False, encoding="utf-8-sig")

    reporte = {
        "semilla": SEMILLA,
        "min_ejemplos_por_clase": MIN_EJEMPLOS_POR_CLASE,
        "total_registros": len(df),
        "oficinas_originales": int(df[COL_OBJETIVO].nunique()),
        "clases_finales": int(n_clases),
        "oficinas_con_clase_propia": oficinas_conservadas,
        "oficinas_agrupadas_en_otras": oficinas_raras,
        "registros_agrupados": int(df[COL_OBJETIVO].isin(oficinas_raras).sum()),
        "tamanos": {"train": len(train), "val": len(val), "test": len(test)},
    }
    with open(f"{carpeta_salida}/reporte_particion.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)

    print(f"\nArchivos generados: train_v3.csv, val_v3.csv, test_v3.csv, "
          f"reporte_particion.json")
    return reporte


if __name__ == "__main__":
    construir_particion("pqrs_sintetico_v2.csv", carpeta_salida=".")
