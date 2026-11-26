# -*- coding: utf-8 -*-
"""
data_loader.py — CARGA DE DATOS
================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

Carga las particiones y construye el texto de entrada de forma idéntica para
las dos rutas. Cada ruta se encarga después de su propio batching (DataLoader
de PyTorch o Dataset de HuggingFace), pero el texto y las etiquetas de partida
son exactamente los mismos.
"""
import pandas as pd

import config
import preprocessing
from label_encoder import CodificadorOficinas


def cargar_particion(ruta_csv, codificador, columna_etiqueta="etiqueta"):
    """
    Devuelve (textos, etiquetas_ids, dataframe_original).

    Los textos salen ya unidos (título + descripción) pero SIN limpiar: cada
    ruta aplica su propia limpieza (clásica o transformer) más adelante.
    """
    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")

    textos = [
        preprocessing.construir_texto_entrada(fila[config.COL_TITULO],
                                              fila[config.COL_DESCRIPCION])
        for _, fila in df.iterrows()
    ]
    etiquetas = codificador.transformar(df[columna_etiqueta].tolist())

    return textos, etiquetas, df


def cargar_todo(columna_etiqueta="etiqueta"):
    """
    Carga las tres particiones y el codificador, en un solo paso.

    Devuelve: codificador, (textos_train, y_train), (textos_val, y_val),
              (textos_test, y_test)
    """
    codificador = CodificadorOficinas().ajustar(config.RUTA_TRAIN,
                                                columna=columna_etiqueta)

    train = cargar_particion(config.RUTA_TRAIN, codificador, columna_etiqueta)
    val = cargar_particion(config.RUTA_VAL, codificador, columna_etiqueta)
    test = cargar_particion(config.RUTA_TEST, codificador, columna_etiqueta)

    print(f"[Datos] train={len(train[0])} | val={len(val[0])} | "
          f"test={len(test[0])} | clases={codificador.num_clases}")

    return codificador, train[:2], val[:2], test[:2]


if __name__ == "__main__":
    cod, (Xtr, ytr), (Xva, yva), (Xte, yte) = cargar_todo()
    print("\nEjemplo de texto de entrada:")
    print(" ", Xtr[0][:130], "...")
    print(" etiqueta:", cod.id_a_oficina[ytr[0]])
