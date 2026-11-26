# -*- coding: utf-8 -*-
"""
convertir_sintetico_v6.py
=========================
Convierte los JSONL aceptados de afterimage/OpenSimula en el corpus v6:

  * deduplicación exacta y casi-duplicados con Jaccard de 13-gramas >= 0,8
    (criterio de Simula, no SequenceMatcher);
  * verificación de etiqueta contra el catálogo;
  * partición 70/15/15 estratificada por clase y agrupada por clúster de
    casi-duplicados (P5);
  * train_v6 / val_v6 / test_v6 + label_map_v6.json + reporte_calidad.json.

Uso:
    python src/convertir_sintetico_v6.py --origen outputs/simula/v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

SEMILLA = 42
PROVEEDOR = os.environ.get("SIMULA_PROVIDER", "gemini").strip().lower()
MODELO = os.environ.get(
    "SIMULA_MODEL",
    "gemini-2.5-flash" if PROVEEDOR == "gemini" else "deepseek-chat",
).strip()
UMBRAL_JACCARD = 0.80
SHINGLE = 13
HASHES = 16
BANDS = 8


def norm(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9ñ]+", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def shingles(texto: str) -> set[str]:
    t = norm(texto)
    if len(t) <= SHINGLE:
        return {t} if t else set()
    return {t[i:i + SHINGLE] for i in range(len(t) - SHINGLE + 1)}


def firma_minhash(grams: set[str], semilla: int = SEMILLA) -> tuple[int, ...]:
    if not grams:
        return tuple([0] * HASHES)
    valores = [int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8, person=b"pqrs").digest(), "big")
               for g in grams]
    base = int.from_bytes(hashlib.blake2b(str(semilla).encode(), digest_size=8).digest(), "big")
    return tuple(min((base + i * 0x9E3779B97F4A7C15 + v) & ((1 << 64) - 1) for v in valores)
                 for i in range(HASHES))


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def agrupar_casi_duplicados(registros: list[dict]) -> list[int]:
    n = len(registros)
    uf = UnionFind(n)
    gramas = [shingles(r["descripcion"]) for r in registros]
    firmas = [firma_minhash(g) for g in gramas]
    cubos: dict[tuple, list[int]] = defaultdict(list)
    for i, firma in enumerate(firmas):
        for b in range(BANDS):
            inicio = b * (HASHES // BANDS)
            cubos[(b,) + firma[inicio:inicio + (HASHES // BANDS)]].append(i)
    for ids in cubos.values():
        if len(ids) < 2:
            continue
        for a_pos in range(len(ids)):
            i = ids[a_pos]
            for j in ids[a_pos + 1:]:
                if uf.find(i) == uf.find(j):
                    continue
                menor, mayor = sorted((len(gramas[i]), len(gramas[j])))
                if menor == 0:
                    continue
                inter = len(gramas[i] & gramas[j])
                if inter / (len(gramas[i]) + len(gramas[j]) - inter) >= UMBRAL_JACCARD:
                    uf.union(i, j)
    return [uf.find(i) for i in range(n)]


def tipo_pqrs(texto: str) -> str:
    t = norm(texto)
    if "reclamo" in t or "cobro" in t or "devolucion" in t:
        return "Reclamo"
    if "queja" in t or "maltrato" in t or "inconformidad" in t:
        return "Queja"
    if "sugerencia" in t or "recomendacion" in t:
        return "Sugerencia"
    if "demanda" in t or "tutela" in t:
        return "Demanda"
    return "Petición"


def complejidad(texto: str) -> str:
    n = len(texto.split())
    return "baja" if n < 80 else ("media" if n < 220 else "alta")


def extraer(rec: dict, clase: dict) -> dict:
    pregunta = str(rec["payload"].get("question", "")).strip()
    respuesta = str(rec["payload"].get("answer", "")).strip()
    lineas = [l.strip() for l in pregunta.splitlines() if l.strip()]
    titulo = lineas[0] if lineas else clase["clase_nombre"]
    if len(titulo) > 180:
        titulo = re.split(r"(?<=[.!?])\s", titulo)[0][:180]
    lineage = rec.get("lineage", {})
    paths = lineage.get("factor_paths", {}) or {}
    hoja = "; ".join(v[-1] for v in paths.values() if v) or "no_disponible"
    etiqueta_valida = norm(clase["clase_nombre"]) in norm(respuesta)
    registro = {
        "id": "",
        "titulo": titulo,
        "descripcion": pregunta,
        "tipo_pqrs": tipo_pqrs(pregunta),
        "clase_id": clase["clase_id"],
        "clase_nombre": clase["clase_nombre"],
        "taxonomia_id": lineage.get("mix_id") or "no_disponible",
        "hoja": hoja,
        "escenario": lineage.get("meta_prompt_id") or "no_disponible",
        "complejidad": complejidad(pregunta),
        "longitud_tokens": len(pregunta.split()),
        "modelo_generador": f"afterimage/OpenSimula:{PROVEEDOR}:{MODELO}",
        "version_prompt": "opensimula-v1",
        "hash_registro": hashlib.sha256(pregunta.encode("utf-8")).hexdigest()[:16],
        "split": "",
        "lineage": json.dumps(lineage, ensure_ascii=False),
        "respuesta_generador": respuesta,
        "etiqueta_valida": bool(etiqueta_valida),
    }
    return registro


def particionar(registros: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    clusters = agrupar_casi_duplicados(registros)
    for r, c in zip(registros, clusters):
        r["cluster"] = c
    rng = random.Random(SEMILLA)
    por_clase: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in registros:
        por_clase[r["clase_nombre"]][r["cluster"]].append(r)

    for nombre, grupos in por_clase.items():
        ids = list(grupos)
        rng.shuffle(ids)
        total = sum(len(grupos[g]) for g in ids)
        if len(ids) < 3:
            for g in ids:
                for r in grupos[g]:
                    r["split"] = "train"
            continue
        # Se reservan grupos: toda clase de val/test debe existir en train.
        train_ids = [ids[0]]
        val_ids = [ids[1]]
        test_ids = [ids[2]]
        resto = ids[3:]
        meta_val = max(1, round(total * 0.15))
        meta_test = max(1, round(total * 0.15))
        n_val = sum(len(grupos[g]) for g in val_ids)
        n_test = sum(len(grupos[g]) for g in test_ids)
        for g in resto:
            tam = len(grupos[g])
            if n_val < meta_val:
                val_ids.append(g)
                n_val += tam
            elif n_test < meta_test:
                test_ids.append(g)
                n_test += tam
            else:
                train_ids.append(g)
        for g in train_ids:
            for r in grupos[g]:
                r["split"] = "train"
        for g in val_ids:
            for r in grupos[g]:
                r["split"] = "val"
        for g in test_ids:
            for r in grupos[g]:
                r["split"] = "test"

    train = [r for r in registros if r["split"] == "train"]
    val = [r for r in registros if r["split"] == "val"]
    test = [r for r in registros if r["split"] == "test"]
    if not train:
        raise SystemExit("La partición dejó train vacío; revisa el corpus.")
    faltantes = sorted({r["clase_nombre"] for r in val + test} -
                       {r["clase_nombre"] for r in train})
    info = {"clusters": len(set(clusters)), "clases_faltantes_en_train": faltantes}
    return train, val, test, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", default="outputs/simula/v1")
    ap.add_argument("--salida", default="data/sintetico/v1")
    args = ap.parse_args()
    raiz = Path(__file__).resolve().parents[1]
    origen = (raiz / args.origen).resolve()
    salida = (raiz / args.salida).resolve()
    salida.mkdir(parents=True, exist_ok=True)

    # El bootstrap se conserva aparte la primera vez que se generan datos Simula.
    marca = salida / "train_v6.csv"
    if marca.exists() and "plantilla_bootstrap" in marca.read_text(encoding="utf-8-sig"):
        respaldo = raiz / "data" / "sintetico" / "bootstrap_v1"
        respaldo.mkdir(parents=True, exist_ok=True)
        for archivo in salida.glob("*_v6.csv"):
            (respaldo / archivo.name).write_text(archivo.read_text(encoding="utf-8-sig"),
                                                 encoding="utf-8-sig")
        print(f"[AVISO] Bootstrap respaldado en {respaldo}")

    catalogo = pd.read_csv(raiz / "data" / "catalogo_oficinas_v6.csv", encoding="utf-8-sig")
    clases = {r["clase_id"]: r.to_dict() for _, r in catalogo.iterrows()}

    registros, rechazados = [], []
    for cid, clase in clases.items():
        ruta = origen / cid / "data" / "train.jsonl"
        if not ruta.exists():
            continue
        for linea in ruta.open(encoding="utf-8"):
            linea = linea.strip()
            if not linea:
                continue
            rec = json.loads(linea)
            reg = extraer(rec, clase)
            (registros if reg["etiqueta_valida"] else rechazados).append(reg)

    if rechazados:
        with (salida / "rechazados.jsonl").open("w", encoding="utf-8") as f:
            for r in rechazados:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    exactos = {}
    for r in registros:
        clave = norm(r["titulo"] + " " + r["descripcion"])
        exactos.setdefault(clave, r)
    duplicados_exactos = len(registros) - len(exactos)
    registros = list(exactos.values())

    clusters = agrupar_casi_duplicados(registros)
    vistos, unicos = set(), []
    for r, c in zip(registros, clusters):
        if c in vistos:
            continue
        vistos.add(c)
        unicos.append(r)
    casi_duplicados = len(registros) - len(unicos)
    registros = unicos
    for i, r in enumerate(registros, start=1):
        r["id"] = f"SIM-{i:06d}"

    train, val, test, info = particionar(registros)

    columnas = ["id", "titulo", "descripcion", "tipo_pqrs", "oficina_responsable",
                "etiqueta", "clase_id", "clase_nombre", "taxonomia_id", "hoja",
                "escenario", "complejidad", "longitud_tokens", "modelo_generador",
                "version_prompt", "hash_registro", "split", "lineage"]
    for nombre, parte in (("train", train), ("val", val), ("test", test)):
        filas = []
        for r in parte:
            fila = dict(r)
            fila["oficina_responsable"] = fila["clase_nombre"]
            fila["etiqueta"] = fila["clase_nombre"]
            filas.append(fila)
        pd.DataFrame(filas, columns=columnas).to_csv(
            salida / f"{nombre}_v6.csv", index=False, encoding="utf-8-sig")

    completas = []
    for r in registros:
        fila = dict(r)
        fila["oficina_responsable"] = fila["clase_nombre"]
        fila["etiqueta"] = fila["clase_nombre"]
        completas.append(fila)
    pd.DataFrame(completas)[columnas].to_csv(salida / "pqrs_sinteticas_v6.csv",
                                             index=False, encoding="utf-8-sig")

    nombres_train = sorted({r["clase_nombre"] for r in train})
    canonico = (raiz / "data" / "sintetico" / "v1").resolve()
    ruta_label_map = (raiz / "data" / "label_map_v6.json"
                      if salida.resolve() == canonico else salida / "label_map_v6.json")
    with ruta_label_map.open("w", encoding="utf-8") as f:
        json.dump({n: i for i, n in enumerate(nombres_train)}, f, ensure_ascii=False, indent=2)

    longitudes = sorted(r["longitud_tokens"] for r in registros)
    p95 = longitudes[int(len(longitudes) * 0.95)] if longitudes else 0
    reporte = {
        "origen": str(origen),
        "aceptados_etiqueta": len(registros),
        "rechazados_etiqueta": len(rechazados),
        "clusters_casi_duplicados": info["clusters"],
        "duplicados_exactos_eliminados": duplicados_exactos,
        "casi_duplicados_eliminados": casi_duplicados,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "clases": {
            "en_catalogo": len(clases),
            "en_train": len(nombres_train),
            "faltantes_en_train": info["clases_faltantes_en_train"],
        },
        "longitud_tokens": {
            "min": longitudes[0] if longitudes else 0,
            "p50": longitudes[len(longitudes) // 2] if longitudes else 0,
            "p95": p95,
            "max": longitudes[-1] if longitudes else 0,
        },
        "cobertura_taxonomica": {
            "hojas_distintas": len({r["hoja"] for r in registros if r["hoja"] != "no_disponible"}),
            "meta": ">= 80 % de hojas del borrador",
            "nota": "verificar contra data/taxonomias_v6.json",
        },
        "advertencias": [
            "No se usa texto real como semilla.",
            "Las 6 clases sin datos reales solo se validan en sintético.",
            "El test real se evalúa aparte con data/real_anonimizado/v1/test_real_v6.csv",
        ],
    }
    with (salida / "reporte_calidad.json").open("w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)
    print(json.dumps(reporte["splits"], ensure_ascii=False))
    print(f"[OK] Corpus v6 en {salida}")


if __name__ == "__main__":
    main()
