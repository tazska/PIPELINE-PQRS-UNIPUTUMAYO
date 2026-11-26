# ADR-002 · 256 tokens para transformers

## Contexto
En v5 `MAX_LONGITUD=128` se fijó con un corpus sintético de hasta ~137 palabras.
El texto real del backup llega a 5.306 caracteres; el percentil 95 ronda 1.870.

## Decisión
- Transformers: `MAX_LONGITUD_TRANSFORMER=256`.
- Ruta clásica: `MAX_LONGITUD_CLASICO=128`.

## Consecuencias
- Menos truncamiento en la prueba real.
- `modelo_transformer.py` de la copia usa explícitamente la constante de
  transformers; no se cambia la ruta clásica.
- El costo de cómputo por lote aumenta de forma moderada.
