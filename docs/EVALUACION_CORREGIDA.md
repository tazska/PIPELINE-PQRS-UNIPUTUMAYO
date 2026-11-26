# Reevaluación v6 corregida: instrucciones

> **Estado en este paquete:** ya implementada en `src/evaluar_v6_corregido.py`
> y ejecutada (`resultados_v6_corregido/`). Para repetirla:
> `python src/evaluar_v6_corregido.py`. Requiere los 18 checkpoints en
> `modelos_v6/` (ver §5 del README).

No hay que reentrenar nada. Solo se vuelve a evaluar con los 18 modelos que ya existen.

## Qué hacer

1. Copiar `evaluar_v6_corregido.py` en la carpeta `src/` del proyecto (al lado de `evaluar_v6_completo.py`). El original no se toca.
2. Desde la raíz del proyecto, con el mismo entorno que usaste para evaluar:

   ```bash
   python src/evaluar_v6_corregido.py
   ```

3. Los resultados quedan en una carpeta nueva, `resultados_v6_corregido/`. No sobrescribe `resultados_v6/`.
4. Comprimir `resultados_v6_corregido/` y pasársela a Kevin. Se puede excluir `real/*/seed_*/probabilidades_real.npz` si pesa mucho.

## Qué cambia respecto a evaluar_v6_completo.py

Modelos, datos, umbral y semillas son los mismos. Cada cambio está marcado en el código con `# [CORRECCIÓN n]`.

| # | Antes | Ahora | Por qué |
|---|---|---|---|
| 1 | F1 macro real sobre la unión de clases verdaderas y predichas (entre 32 y 35, según el modelo) | F1 macro sobre las 29 clases con casos reales, igual para todos los modelos. El valor anterior se guarda como `f1_macro_union` | Con la unión, cada modelo se promediaba sobre un número distinto de clases, y una predicción hacia una clase sin casos reales se castigaba dos veces |
| 2 | IC entre semillas con 1,96·s/√3 | t de Student con 2 gl (4,303) | Con n = 3, usar 1,96 da intervalos demasiado estrechos |
| 3 | IC bootstrap solo con la semilla 42 | IC bootstrap de la media de las 3 semillas (mismos índices remuestreados) | El valor puntual es la media de 3 semillas; antes la accuracy de RNN (0,0988) quedaba fuera de su propio IC |
| 4 | Predicciones reales solo de la semilla 42 | Predicciones, matriz y probabilidades de cada semilla en `real/<modelo>/seed_<n>/` | Para poder verificar y recalcular |
| 5 | McNemar sin corrección, solo con la semilla 42 | McNemar con ajuste de Holm (15 pares), en cada semilla | 15 pruebas simultáneas inflan los falsos positivos |
| 6 | — | `pct_pred_clases_sin_datos`: % de PQRS reales enviadas a alguna de las 6 oficinas sin casos reales | Error operativo concreto, medido aparte del F1 |
| 7 | "Baseline mayoritario ≈ 0,147" junto al F1 macro | Línea base como accuracy (0,147) y como F1 macro (0,009) | 0,147 es una accuracy y no se puede comparar con un F1 macro |

## Resultado esperado (semilla 42, ya verificado con las predicciones guardadas)

| Modelo | Accuracy | F1 macro 29 clases | F1 macro unión (antes) | Enviadas a clases sin datos |
|---|---|---|---|---|
| DistilBERT | 0,2467 | 0,1776 | 0,1610 | 4,0 % |
| DistilBETO | 0,2447 | 0,1642 | 0,1401 | 6,9 % |
| ALBETO | 0,1950 | 0,1587 | 0,1315 | 5,4 % |
| GRU | 0,1836 | 0,1379 | 0,1176 | 7,3 % |
| LSTM | 0,1816 | 0,1323 | 0,1097 | 5,7 % |
| RNN | 0,0650 | 0,0474 | 0,0393 | 16,6 % |

Si al correrlo la semilla 42 no da estos valores, avisar antes de seguir.
