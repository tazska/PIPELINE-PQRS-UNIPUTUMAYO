# -*- coding: utf-8 -*-
"""Comprobación rápida de datos y artefactos del pipeline PQRS v6."""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
COMPROBACIONES = [
    ("catálogo 35 clases", "data/catalogo_oficinas_v6.csv", 35),
    ("train_v6", "data/sintetico/v1/train_v6.csv", 5298),
    ("val_v6", "data/sintetico/v1/val_v6.csv", 1123),
    ("test_v6", "data/sintetico/v1/test_v6.csv", 1123),
    ("test real", "data/real_anonimizado/v1/test_real_v6.csv", 523),
]


def main() -> int:
    fallos = 0
    for nombre, relativa, esperado in COMPROBACIONES:
        ruta = RAIZ / relativa
        if not ruta.exists():
            print(f"[FALTA] {nombre}: {relativa}")
            fallos += 1
            continue
        n = len(pd.read_csv(ruta))
        if n == esperado:
            print(f"[OK] {nombre}: {n} filas")
        else:
            print(f"[REVISAR] {nombre}: {n} filas (esperado {esperado})")
            fallos += 1

    for carpeta in ("resultados_v6", "resultados_v6_corregido", "resultados_v6_cv_real"):
        if (RAIZ / carpeta).exists():
            print(f"[OK] {carpeta}")
        else:
            print(f"[FALTA] {carpeta}")
            fallos += 1

    if not (RAIZ / "modelos_v6").glob("*/seed_*/*.pt"):
        print("[INFO] modelos_v6 sin checkpoints: ejecuta `make train` o restáuralos (§5 del README)")

    print("\nTodo correcto." if fallos == 0 else f"\n{fallos} comprobación(es) con problemas.")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
