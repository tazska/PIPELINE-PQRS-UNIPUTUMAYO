# ADR-003 · El corpus real es solo prueba externa

## Contexto
El plan §8 exige que el corpus real no se use para generar, ajustar
hiperparámetros ni elegir modelo.

## Decisión
`data/real_anonimizado/v1/test_real_v6.csv` contiene las 523 PQRS etiquetadas y
se evalúa una sola vez con `src/evaluar_real_v6.py`. Las particiones
`train_v6/val_v6/test_v6` provienen exclusivamente de datos sintéticos.

## Consecuencias
- La comparación con v5 es honesta en términos de dominio.
- La brecha sintético→real se reporta como resultado, no como anomalía.
- Cualquier reentrenamiento con texto real invalidaría el experimento.
