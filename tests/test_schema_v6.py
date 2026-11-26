# -*- coding: utf-8 -*-
"""Verificaciones de esquema y de la partición v6 (sin dependencias de modelo)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
COLS_PIPELINE = {"titulo", "descripcion", "oficina_responsable", "etiqueta"}
PROHIBIDAS = {"requester_email", "access_token", "jhi_user", "notificacion", "correo_oficina"}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def main() -> None:
    catalogo = pd.read_csv(DATA / "catalogo_oficinas_v6.csv", encoding="utf-8-sig")
    assert len(catalogo) == 35, f"catálogo con {len(catalogo)} clases"
    assert catalogo["clase_id"].is_unique
    assert catalogo["clase_nombre"].is_unique
    assert set(catalogo.loc[catalogo["no_validable_con_datos_reales"], "clase_nombre"]) == {
        "Apoyo Psicosocial", "Articulación", "Egresados", "Moodle", "Posgrados", "Gratuidad"
    }

    real = pd.read_csv(DATA / "real_anonimizado" / "v1" / "pqrs_reales_anon.csv", encoding="utf-8-sig")
    assert len(real) == 531, f"corpus real con {len(real)} filas"
    assert not (PROHIBIDAS & set(real.columns)), "columnas prohibidas en el corpus real"
    etiquetado = real[real["split"] == "real_test"]
    assert len(etiquetado) == 523, f"filas etiquetadas: {len(etiquetado)}"
    assert (real["split"] == "unlabeled").sum() == 8
    assert set(etiquetado["clase_nombre"]) <= set(catalogo["clase_nombre"])

    train = pd.read_csv(DATA / "sintetico" / "v1" / "train_v6.csv", encoding="utf-8-sig")
    val = pd.read_csv(DATA / "sintetico" / "v1" / "val_v6.csv", encoding="utf-8-sig")
    test = pd.read_csv(DATA / "sintetico" / "v1" / "test_v6.csv", encoding="utf-8-sig")
    for nombre, d in (("train", train), ("val", val), ("test", test)):
        assert COLS_PIPELINE <= set(d.columns), f"faltan columnas en {nombre}: {COLS_PIPELINE - set(d.columns)}"
        assert len(d) > 0
        assert set(d["etiqueta"]) <= set(catalogo["clase_nombre"]), f"etiqueta fuera de catálogo en {nombre}"

    assert set(train["etiqueta"]) == set(catalogo["clase_nombre"]), "train no cubre las 35 clases"
    faltantes = (set(val["etiqueta"]) | set(test["etiqueta"])) - set(train["etiqueta"])
    assert not faltantes, f"clases de val/test ausentes en train: {faltantes}"

    t = {parte: {norm(x) for x in d["descripcion"]} for parte, d in
         (("train", train), ("val", val), ("test", test))}
    compartidos = (t["train"] & t["val"]) | (t["train"] & t["test"]) | (t["val"] & t["test"])
    assert not compartidos, f"{len(compartidos)} textos compartidos entre particiones"

    reales = {norm(x) for x in real["descripcion"]}
    contaminacion = (t["train"] | t["val"] | t["test"]) & reales
    assert not contaminacion, f"{len(contaminacion)} textos reales en el corpus sintético"

    with (DATA / "label_map_v6.json").open(encoding="utf-8") as f:
        label_map = json.load(f)
    assert set(label_map) == set(train["etiqueta"])
    assert sorted(label_map, key=label_map.get) == sorted(train["etiqueta"].unique())

    print("OK: catálogo 35, real 531/523, particiones sin fuga, label_map consistente.")


if __name__ == "__main__":
    sys.exit(main())
