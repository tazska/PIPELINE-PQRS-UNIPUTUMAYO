# Informe de resultados v6

Institución Universitaria del Putumayo · Ventanilla Única · Reentrenamiento del clasificador de PQRS

## 1. Qué se evaluó

- Corpus sintético: 7544 registros, 35 clases, generados con OpenSimula (DeepSeek `deepseek-chat`).
- Particiones: train 5298, val 1123, test 1123.
- Prueba real: 523 PQRS anonimizadas que nunca participaron en generación, ajuste ni selección.
- Semillas: 42, 1337 y 2026. Se reporta media ± IC 95 % entre semillas.

## 2. Tabla comparativa

| Modelo     |   F1 macro sint. |   F1 macro real | IC 95 % real     |   Accuracy real |   ΔF1 dominio |    ECE | Cobertura   | Precisión auto   |
|:-----------|-----------------:|----------------:|:-----------------|----------------:|--------------:|-------:|:------------|:-----------------|
| DistilBETO |           0.8413 |          0.149  | [0.1378, 0.1603] |          0.2518 |        0.6923 | 0.6256 | 88.0%       | 27.0%            |
| DistilBERT |           0.8555 |          0.1455 | [0.1240, 0.1671] |          0.2186 |        0.71   | 0.6553 | 87.4%       | 23.1%            |
| ALBETO     |           0.8071 |          0.1272 | [0.1208, 0.1336] |          0.188  |        0.6799 | 0.6126 | 77.4%       | 20.8%            |
| GRU        |           0.7696 |          0.1165 | [0.1006, 0.1324] |          0.1816 |        0.6531 | 0.4556 | 52.5%       | 22.6%            |
| LSTM       |           0.7589 |          0.101  | [0.0904, 0.1115] |          0.1619 |        0.658  | 0.4239 | 45.8%       | 23.1%            |
| RNN        |           0.4004 |          0.0499 | [0.0374, 0.0624] |          0.0988 |        0.3505 | 0.49   | 46.1%       | 15.2%            |

Baseline mayoritario en real: **0.147** (predecir siempre «Rectoría»).

## 3. Brecha de dominio

ΔF1 = F1_sintético − F1_real. Todos los modelos muestran una brecha grande: el corpus sintético es aprendible (F1 0,76–0,86 en su propia distribución), pero no representa el dominio real de Ventanilla Única. Esta brecha es el hallazgo principal, no una anomalía.

## 4. Cobertura y precisión con umbral 0,6

El umbral 0,6 fue calibrado sobre la confianza del sintético. En real, la cobertura automática es alta (hasta 88 % en DistilBETO) pero la precisión de lo enrutado automáticamente cae a 21–27 %. Conclusión: **el umbral no es transferible sin recalibrar**; debe ajustarse con las probabilidades reales (`resultados_v6/real/<modelo>/curva_cobertura_precision.csv`).

## 5. McNemar (semilla 42, α = 0,05)

- RNN vs LSTM: p = 0.0000 (chi2_con_correccion)
- RNN vs GRU: p = 0.0000 (chi2_con_correccion)
- RNN vs DistilBERT: p = 0.0000 (chi2_con_correccion)
- RNN vs DistilBETO: p = 0.0000 (chi2_con_correccion)
- RNN vs ALBETO: p = 0.0000 (chi2_con_correccion)
- LSTM vs GRU: p = 1.0000 (chi2_con_correccion)
- LSTM vs DistilBERT: p = 0.0033 (chi2_con_correccion)
- LSTM vs DistilBETO: p = 0.0055 (chi2_con_correccion)
- LSTM vs ALBETO: p = 0.5725 (chi2_con_correccion)
- GRU vs DistilBERT: p = 0.0042 (chi2_con_correccion)
- GRU vs DistilBETO: p = 0.0037 (chi2_con_correccion)
- GRU vs ALBETO: p = 0.6272 (chi2_con_correccion)
- DistilBERT vs DistilBETO: p = 1.0000 (chi2_con_correccion)
- DistilBERT vs ALBETO: p = 0.0090 (chi2_con_correccion)
- DistilBETO vs ALBETO: p = 0.0124 (chi2_con_correccion)

## 6. Lectura honesta

- Ningún modelo alcanza el objetivo de macro-F1 real ≥ 0,50; el mejor es DistilBETO con 0,149 y accuracy real 0,252, por encima del baseline de 0,147 pero lejos de un despliegue automático.
- El desempeño relativo se mantiene: transformers > GRU > LSTM > RNN, consistente entre sintético y real.
- La calibración es pobre (ECE 0,42–0,66): las probabilidades no deben usarse como confianza operativa sin recalibración (p. ej. temperatura o isotónica sobre validación real, que aquí no puede usarse porque el real es solo prueba).
- Las clases con menos de 10 casos reales no admiten F1 por clase; el detalle está en `resultados_v6/real/<modelo>/reporte_por_clase.json` con el campo `reportable`.

## 6.1 Curva de aprendizaje (P9)

Proxy DistilBETO, 3 semillas, 8 épocas. Regla del plan §5.4: se adopta el N más pequeño cuya ganancia sea < 1 punto y cuyo IC 95 % se solape con el escalón siguiente.

|   n_por_clase |   registros_train |   f1_macro_media |   f1_macro_std |   f1_macro_ic95_low |   f1_macro_ic95_high |
|--------------:|------------------:|-----------------:|---------------:|--------------------:|---------------------:|
|       25.0000 |          875.0000 |           0.7649 |         0.0244 |              0.7373 |               0.7925 |
|       50.0000 |         1750.0000 |           0.8031 |         0.0059 |              0.7964 |               0.8098 |
|      100.0000 |         3500.0000 |           0.8302 |         0.0044 |              0.8253 |               0.8352 |
|      200.0000 |         4776.0000 |           0.8485 |         0.0075 |              0.8400 |               0.8570 |
|      400.0000 |         5298.0000 |           0.8545 |         0.0014 |              0.8529 |               0.8562 |

Codo empírico: **N = 200 por clase** (≈ 7000 registros sintéticos).

## 7. Artefactos

- `modelos_v6/<modelo>/seed_<n>/modelo.pt` (18 checkpoints)
- `resultados_v6/<modelo>/seed_<n>/` (métricas sintéticas e historial)
- `resultados_v6/real/<modelo>/` (matriz de confusión, predicciones, probabilidades, reporte por clase y curva cobertura-precisión)
- `resultados_v6/tabla_modelos.csv`, `resultados_v6/evaluacion_v6.json`
- `resultados_v6/curva_aprendizaje.csv` y `.png` (P9)

## 8. Limitaciones declaradas

- El profesor de OpenSimula es DeepSeek, no Gemini 2.5 Flash (ver ADR-005).
- La auditoría manual de PII (50 registros, doble anotación) sigue pendiente.
- El ruido de etiqueta real (19 grupos duplicados con distinta oficina) no se corrigió; se reporta como limitación.
- La curva de aprendizaje usa DistilBETO como proxy y un presupuesto reducido de épocas.