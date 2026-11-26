# -*- coding: utf-8 -*-
"""
construir_dataset_v5.py — Dataset sin duplicados ni fuga entre conjuntos
=========================================================================
ARCHIVO COMPARTIDO. Reemplaza a split_dataset.py (v3).

Por qué existe
--------------
La partición v3 se hizo fila por fila sobre un corpus sintético con plantillas
repetidas: 550 registros con solo 274 descripciones distintas. Al partir sin
agrupar, 33 de los 55 registros de prueba quedaron con texto idéntico a uno de
entrenamiento, y 37 de 55 en validación. Las métricas sobre v3 mezclaban
memorización con generalización.

Qué hace
--------
1. Une el corpus v3 (train+val+test) con los CSV por dependencia
   (data/fuentes_dependencias/pqrs_*_itp.csv).
2. Normaliza el texto y elimina duplicados exactos.
3. Elimina textos ambiguos: el mismo texto etiquetado con más de una oficina.
4. Agrupa casi-duplicados (similitud >= 0.90) para que nunca queden en
   conjuntos distintos.
5. Parte 80/10/10 por GRUPOS, estratificado por la clase objetivo.
6. Verifica: cero solapamiento exacto y casi exacto entre conjuntos, y las
   26 clases presentes en los tres.

Uso:  python construir_dataset_v5.py      (desde base_compartida/)
"""
import glob
import json
import os
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config

SEMILLA = config.SEMILLA
UMBRAL_CASI_DUP = 0.90
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
COLUMNAS = ["id", "fecha", "titulo", "descripcion", "tipo_pqrs", "oficina_responsable",
            "correo_oficina", "canal_recepcion", "longitud_categoria", "etiqueta"]


def similitud(a, b):
    """Similitud simétrica. SequenceMatcher no lo es por defecto: con autojunk
    activo trata como ruido los caracteres frecuentes en textos largos, y
    sim(a, b) puede diferir de sim(b, a). Se desactiva autojunk y se usa
    quick_ratio (cota superior) como filtro rápido."""
    m = SequenceMatcher(None, a, b, autojunk=False)
    if m.quick_ratio() < UMBRAL_CASI_DUP:
        return 0.0
    return m.ratio()


def norm(t):
    t = str(t).lower()
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]", " ", t)).strip()


def cargar_v3():
    partes = [pd.read_csv(os.path.join(DATA, f"{n}_v3.csv")) for n in ("train", "val", "test")]
    d = pd.concat(partes, ignore_index=True)
    d["origen"] = "v3"
    return d


def cargar_fuentes():
    archivos = sorted(glob.glob(os.path.join(DATA, "fuentes_dependencias", "pqrs_*_itp.csv")))
    d = pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)
    # Adaptación de esquema: el subtema de la fuente cumple la función de título
    # (mismo estilo que los títulos de v3); el mensaje es la descripción.
    return pd.DataFrame({
        "id": ["DEP-%05d" % i for i in range(len(d))],
        "fecha": d["fecha"],
        "titulo": d["etiqueta"],
        "descripcion": d["mensaje"],
        "tipo_pqrs": d["tipo_pqrs"],
        "oficina_responsable": d["oficina_responsable"],
        "correo_oficina": d["correo_oficina"],
        "canal_recepcion": d["canal_recepcion"],
        "longitud_categoria": d["longitud_categoria"],
        "etiqueta": d["oficina_responsable"],
        "origen": "dependencias",
    })


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def agrupar_casi_duplicados(textos):
    uf = UnionFind(len(textos))
    orden = sorted(range(len(textos)), key=lambda i: len(textos[i]))
    for a_pos, i in enumerate(orden):
        for j in orden[a_pos + 1:]:
            li, lj = len(textos[i]), len(textos[j])
            if lj > li * 1.25 + 5:
                break
            if similitud(textos[i], textos[j]) >= UMBRAL_CASI_DUP:
                uf.union(i, j)
    return [uf.find(i) for i in range(len(textos))]


def main():
    v3, dep = cargar_v3(), cargar_fuentes()
    clases_v3 = set(v3["etiqueta"])
    assert set(dep["etiqueta"]) <= clases_v3, "Oficina de las fuentes sin clase en v3"

    todo = pd.concat([v3, dep], ignore_index=True)
    reporte = {"filas_v3": len(v3), "filas_dependencias": len(dep)}
    todo["n"] = todo["descripcion"].fillna("").map(norm)
    todo = todo[todo["n"].str.len() > 0]

    # Textos ambiguos: mismo texto con más de una oficina -> se descartan
    oficinas_por_texto = todo.groupby("n")["etiqueta"].nunique()
    ambiguos = set(oficinas_por_texto[oficinas_por_texto > 1].index)
    reporte["textos_ambiguos_descartados"] = len(ambiguos)
    todo = todo[~todo["n"].isin(ambiguos)]

    # Duplicados exactos: se conserva la versión de v3 cuando existe
    todo = todo.sort_values("origen", key=lambda s: s.ne("v3")).drop_duplicates("n")
    todo = todo.reset_index(drop=True)
    reporte["registros_unicos"] = len(todo)

    # Casi-duplicados -> mismo grupo
    todo["grupo"] = agrupar_casi_duplicados(todo["n"].tolist())
    reporte["grupos"] = int(todo["grupo"].nunique())
    reporte["registros_en_grupos_de_casi_duplicados"] = int(
        todo["grupo"].map(todo["grupo"].value_counts()).gt(1).sum())

    # Partición 80/10/10 por grupos, estratificada por clase
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEMILLA)
    folds = list(sgkf.split(todo, todo["etiqueta"], groups=todo["grupo"]))
    # Algunas clases tienen solo 8-9 grupos, de modo que un pliegue puede quedar
    # sin alguna. Se recorren los pares (test, val) en orden fijo y se toma el
    # primero que deja las 26 clases en ambos: la elección es determinista y
    # no depende de ningún resultado de modelo.
    n_clases = todo["etiqueta"].nunique()
    par = None
    for i in range(len(folds)):
        for j in range(len(folds)):
            if i == j:
                continue
            if (todo.iloc[folds[i][1]]["etiqueta"].nunique() == n_clases and
                    todo.iloc[folds[j][1]]["etiqueta"].nunique() == n_clases):
                par = (i, j)
                break
        if par:
            break
    assert par is not None, "Ningún par de pliegues contiene todas las clases"
    reporte["pliegues_test_val"] = list(par)
    idx_test = folds[par[0]][1]
    idx_val = folds[par[1]][1]
    usados = set(idx_test) | set(idx_val)
    idx_train = np.array([i for i in range(len(todo)) if i not in usados])

    conjuntos = {"train": todo.iloc[idx_train], "val": todo.iloc[idx_val], "test": todo.iloc[idx_test]}

    # ---------------- Verificación ----------------
    grupos = {k: set(v["grupo"]) for k, v in conjuntos.items()}
    textos = {k: set(v["n"]) for k, v in conjuntos.items()}
    verif = {
        "grupos_compartidos_train_val": len(grupos["train"] & grupos["val"]),
        "grupos_compartidos_train_test": len(grupos["train"] & grupos["test"]),
        "grupos_compartidos_val_test": len(grupos["val"] & grupos["test"]),
        "textos_exactos_compartidos": len((textos["train"] & textos["test"]) | (textos["train"] & textos["val"])
                                          | (textos["val"] & textos["test"])),
        "clases_por_conjunto": {k: int(v["etiqueta"].nunique()) for k, v in conjuntos.items()},
    }
    # Casi-duplicados cruzados (verificación independiente del agrupamiento)
    tr_list = list(textos["train"])
    cruzados = 0
    for t in list(textos["val"]) + list(textos["test"]):
        for y in tr_list:
            if abs(len(t) - len(y)) < 0.25 * max(len(t), len(y)) + 5 and \
                    similitud(t, y) >= UMBRAL_CASI_DUP:
                cruzados += 1
                break
    verif["casi_duplicados_val_test_vs_train"] = cruzados

    for k, v in conjuntos.items():
        v[COLUMNAS].sample(frac=1, random_state=SEMILLA).to_csv(
            os.path.join(DATA, f"{k}_v5.csv"), index=False, encoding="utf-8")

    conteo = pd.DataFrame({k: v["etiqueta"].value_counts() for k, v in conjuntos.items()}).fillna(0).astype(int)
    conteo["total"] = conteo.sum(axis=1)
    conteo = conteo.sort_values("total", ascending=False)
    reporte.update({
        "tamanos": {k: len(v) for k, v in conjuntos.items()},
        "ratio_desbalance_train": round(conteo["train"].max() / conteo["train"].min(), 2),
        "origen_por_conjunto": {k: v["origen"].value_counts().to_dict() for k, v in conjuntos.items()},
        "verificacion": verif,
    })
    with open(os.path.join(DATA, "reporte_dataset_v5.json"), "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)
    conteo.to_csv(os.path.join(DATA, "conteo_clases_v5.csv"), encoding="utf-8")
    return reporte, conteo


if __name__ == "__main__":
    rep, conteo = main()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(conteo.to_string())
