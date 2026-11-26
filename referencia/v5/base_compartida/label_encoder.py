# -*- coding: utf-8 -*-
"""
label_encoder.py — CODIFICACIÓN DE LA VARIABLE OBJETIVO
========================================================
ARCHIVO COMPARTIDO — NO MODIFICAR SIN ACORDARLO ENTRE LOS DOS.

Convierte el nombre de la oficina responsable a un id numérico y viceversa.

Regla crítica: el mapa se construye EXCLUSIVAMENTE desde train. Si se
construyera desde el dataset completo, el modelo tendría reservada una salida
para clases que solo existen en test, lo cual es fuga de información.

Los dos deben usar EL MISMO label_map.json. Si cada uno genera el suyo, los
ids de las clases no coinciden y las matrices de confusión del Objetivo 4 no
se pueden comparar entre modelos.
"""
import json
import pandas as pd

import config


class CodificadorOficinas:

    def __init__(self):
        self.oficina_a_id = {}
        self.id_a_oficina = {}
        self.ajustado = False

    def ajustar(self, ruta_train=None, columna=None):
        ruta_train = ruta_train or config.RUTA_TRAIN
        columna = columna or "etiqueta"

        df = pd.read_csv(ruta_train, encoding="utf-8-sig")
        oficinas = sorted(df[columna].dropna().unique().tolist())

        self.oficina_a_id = {of: i for i, of in enumerate(oficinas)}
        self.id_a_oficina = {i: of for of, i in self.oficina_a_id.items()}
        self.ajustado = True

        print(f"[CodificadorOficinas] {len(oficinas)} clases, "
              f"construidas solo desde train.")
        return self

    @property
    def num_clases(self):
        assert self.ajustado, "El codificador no ha sido ajustado."
        return len(self.oficina_a_id)

    @property
    def nombres_clases(self):
        """Nombres ordenados por id — necesario para classification_report."""
        assert self.ajustado, "El codificador no ha sido ajustado."
        return [self.id_a_oficina[i] for i in range(len(self.id_a_oficina))]

    def transformar(self, oficinas):
        assert self.ajustado, "El codificador no ha sido ajustado."
        faltantes = [o for o in oficinas if o not in self.oficina_a_id]
        if faltantes:
            raise ValueError(
                f"Clases no vistas en train: {sorted(set(faltantes))}. "
                "Vuelve a ejecutar split_dataset.py: la partición debe "
                "garantizar que toda clase de val/test exista en train."
            )
        return [self.oficina_a_id[o] for o in oficinas]

    def invertir(self, ids):
        assert self.ajustado, "El codificador no ha sido ajustado."
        return [self.id_a_oficina[int(i)] for i in ids]

    def guardar(self, ruta_json=None):
        ruta_json = ruta_json or config.RUTA_LABEL_MAP
        with open(ruta_json, "w", encoding="utf-8") as f:
            json.dump(self.oficina_a_id, f, ensure_ascii=False, indent=2)
        print(f"[CodificadorOficinas] Guardado en {ruta_json}")

    def cargar(self, ruta_json=None):
        ruta_json = ruta_json or config.RUTA_LABEL_MAP
        with open(ruta_json, encoding="utf-8") as f:
            self.oficina_a_id = json.load(f)
        self.id_a_oficina = {i: of for of, i in self.oficina_a_id.items()}
        self.ajustado = True
        return self


if __name__ == "__main__":
    enc = CodificadorOficinas().ajustar("train_v3.csv")
    print("Clases:", enc.num_clases)
    print("Primeras 5:", enc.nombres_clases[:5])
