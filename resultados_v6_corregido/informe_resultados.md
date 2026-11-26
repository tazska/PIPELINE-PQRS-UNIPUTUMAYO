# Informe de resultados v6 (corregido)

Umbral de revisión: 0.6. Semillas: [42, 1337, 2026]. IC 95 % entre semillas con t de Student (n-1 gl). IC real por bootstrap (1000 remuestreos) de la media de las semillas.

F1 macro real promediado sobre las 29 clases con casos reales. Clases sin casos reales (solo validadas en sintético): Apoyo Psicosocial, Articulación, Egresados, Gratuidad, Moodle, Posgrados.

Línea base mayoritaria (Rectoría): accuracy 0.1472; F1 macro 0.0089.

## Tabla comparativa

| modelo     |   f1_macro_sintetico | f1_macro_sintetico_ic95_t                |   f1_macro_real_29 | f1_macro_real_ic95_t                        | f1_macro_real_ic95_bootstrap               |   f1_macro_real_union |   accuracy_real | accuracy_real_ic95_bootstrap               |    ece |   cobertura_auto |   precision_umbral |   pct_pred_clases_sin_datos |   brecha_dominio_f1_macro |
|:-----------|---------------------:|:-----------------------------------------|-------------------:|:--------------------------------------------|:-------------------------------------------|----------------------:|----------------:|:-------------------------------------------|-------:|-----------------:|-------------------:|----------------------------:|--------------------------:|
| DistilBETO |               0.8413 | [0.8325804378987005, 0.8500696513044808] |             0.1712 | [0.1479840715749431, 0.19442148716790814]   | [0.12482617508814861, 0.19944672976281932] |                0.1490 |          0.2518 | [0.218610579987253, 0.28935627788400253]   | 0.6256 |           0.8795 |             0.2703 |                      0.0605 |                    0.6701 |
| DistilBERT |               0.8555 | [0.8336207229001922, 0.877411132517981]  |             0.1649 | [0.13020967723008303, 0.19951637202249833]  | [0.11621047237003392, 0.1952170167464388]  |                0.1455 |          0.2186 | [0.18865519439133205, 0.24665391969407266] | 0.6553 |           0.8744 |             0.2308 |                      0.0529 |                    0.6907 |
| ALBETO     |               0.8071 | [0.7891655688805416, 0.8250502111651722] |             0.1506 | [0.1293445198311969, 0.17190909617226116]   | [0.10858572603716435, 0.179725459804642]   |                0.1272 |          0.1880 | [0.16124920331421289, 0.2173518164435946]  | 0.6126 |           0.7744 |             0.2082 |                      0.0433 |                    0.6565 |
| GRU        |               0.7696 | [0.7205145154918653, 0.8187281511069486] |             0.1366 | [0.09570281489755225, 0.17754585445766732]  | [0.10006718541070651, 0.15856583302432406] |                0.1165 |          0.1816 | [0.15742511153601021, 0.20779158699808795] | 0.4556 |           0.5252 |             0.2260 |                      0.0707 |                    0.6330 |
| LSTM       |               0.7589 | [0.7556425920472079, 0.7622351277442172] |             0.1186 | [0.08286085605823312, 0.15428560524126386]  | [0.08638405921875277, 0.14020745351357086] |                0.1010 |          0.1619 | [0.13765137029955385, 0.18739643084767366] | 0.4239 |           0.4583 |             0.2305 |                      0.0612 |                    0.6404 |
| RNN        |               0.4004 | [0.355250860111201, 0.4455728066992525]  |             0.0597 | [0.026345015521361863, 0.09297220634381767] | [0.04158299113222411, 0.0725481828514409]  |                0.0499 |          0.0988 | [0.08094327597195666, 0.11918419375398343] | 0.4900 |           0.4608 |             0.1517 |                      0.1396 |                    0.3408 |

## Brecha de dominio

ΔF1 = F1_sintético (35 clases) − F1_real (clases con casos reales).

## McNemar (α = 0,05, ajuste de Holm sobre 15 pares)

Semilla 42; entre paréntesis, en cuántas de las 3 semillas el par es significativo tras Holm.

- RNN vs LSTM: p=0.0000, p_Holm=0.0000 (chi2_con_correccion; b01=20, b10=81) [2/3]
- RNN vs GRU: p=0.0000, p_Holm=0.0000 (chi2_con_correccion; b01=17, b10=79) [2/3]
- RNN vs DistilBERT: p=0.0000, p_Holm=0.0000 (chi2_con_correccion; b01=18, b10=113) [3/3]
- RNN vs DistilBETO: p=0.0000, p_Holm=0.0000 (chi2_con_correccion; b01=21, b10=115) [3/3]
- RNN vs ALBETO: p=0.0000, p_Holm=0.0000 (chi2_con_correccion; b01=20, b10=88) [2/3]
- LSTM vs GRU: p=1.0000, p_Holm=1.0000 (chi2_con_correccion; b01=45, b10=46) [1/3]
- LSTM vs DistilBERT: p=0.0033, p_Holm=0.0328 (chi2_con_correccion; b01=46, b10=80) [2/3]
- LSTM vs DistilBETO: p=0.0055, p_Holm=0.0387 (chi2_con_correccion; b01=50, b10=83) [3/3]
- LSTM vs ALBETO: p=0.5725, p_Holm=1.0000 (chi2_con_correccion; b01=53, b10=60) [0/3]
- GRU vs DistilBERT: p=0.0042, p_Holm=0.0337 (chi2_con_correccion; b01=46, b10=79) [1/3]
- GRU vs DistilBETO: p=0.0037, p_Holm=0.0332 (chi2_con_correccion; b01=41, b10=73) [2/3]
- GRU vs ALBETO: p=0.6272, p_Holm=1.0000 (chi2_con_correccion; b01=50, b10=56) [0/3]
- DistilBERT vs DistilBETO: p=1.0000, p_Holm=1.0000 (chi2_con_correccion; b01=42, b10=41) [1/3]
- DistilBERT vs ALBETO: p=0.0090, p_Holm=0.0538 (chi2_con_correccion; b01=63, b10=36) [0/3]
- DistilBETO vs ALBETO: p=0.0124, p_Holm=0.0621 (chi2_con_correccion; b01=63, b10=37) [1/3]

## Reglas de honestidad (plan §8)

- El corpus real nunca participó en generación, ajuste ni selección.
- La métrica principal predefinida es macro-F1 sobre lo real.
- Las clases con n<10 en lo real no se reportan individualmente.
- Se publica la matriz de confusión completa de cada semilla.