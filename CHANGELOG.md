# Changelog — PIPELINE PQRS UNIPUTUMAYO

## v6 (corrida completa) — 2026-11-18
- Catálogo congelado en **35 dependencias** (6 sin datos reales).
- Corpus sintético de **7.544 PQRS** con **OpenSimula (afterimage)** + DeepSeek
  `deepseek-chat`; partición 5.298 / 1.123 / 1.123 sin fuga.
- **18 checkpoints**: RNN, LSTM, GRU, DistilBERT, DistilBETO, ALBETO × semillas
  42 / 1337 / 2026.
- Evaluación externa sobre **523 PQRS reales** y artefactos en `resultados_v6/`:
  tabla, informe, matrices, predicciones, probabilidades, curvas
  cobertura–precisión, ECE, McNemar y brecha de dominio.
- Notebook reproducible, API FastAPI y pruebas.

## v6 — reevaluación corregida — 2026-11-21
- `src/evaluar_v6_corregido.py` y `resultados_v6_corregido/`.
- F1 macro real sobre las **29 clases con casos reales** (igual para todos).
- IC entre semillas con **t de Student**; bootstrap de la media de 3 semillas.
- McNemar con **ajuste de Holm** (15 pares) por semilla.
- Nueva métrica `pct_pred_clases_sin_datos`.

## v6 — experimento complementario con PQRS reales — 2026-11-24
- `src/experimento_cv_real.py` y `resultados_v6_cv_real/`.
- DistilBETO entrenado con sintético + reales en **validación cruzada 5-fold**
  (sin fuga por grupos de duplicados), *temperature scaling* y umbral.
- Resultado: accuracy real **0,4704** (vs 0,2447), F1 macro real **0,3290**
  (vs 0,1642), ECE calibrado **0,0680**; McNemar p ≈ 1·10⁻²⁰.

## Empaquetado de entrega — 2026-11-26
- Todo el proyecto consolidado en `PIPELINE PQRS UNIPUTUMAYO/`.
- Añadidos `requirements.txt`, `scripts/verificar.py`, README maestro,
  herramientas de extracción, plan rector y referencia v5.
