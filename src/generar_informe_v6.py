# -*- coding: utf-8 -*-
"""
generar_informe_v6.py — informe de resultados legible (P8)
==========================================================
Lee `resultados_v6/evaluacion_v6.json` y `resultados_v6/tabla_modelos.csv`
(producidos por `evaluar_v6_completo.py`) y escribe un informe Markdown con
tablas formateadas, baseline mayoritario, IC, McNemar y lectura crítica.

Uso:
    python src/generar_informe_v6.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados_v6"


def fmt(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else str(x)


def main():
    tabla = pd.read_csv(RES / "tabla_modelos.csv", encoding="utf-8-sig")
    with open(RES / "evaluacion_v6.json", encoding="utf-8") as f:
        ev = json.load(f)

    real = pd.read_csv(RAIZ / "data/real_anonimizado/v1/test_real_v6.csv",
                       encoding="utf-8-sig")
    baseline = real["etiqueta"].value_counts().max() / len(real)
    clase_base = real["etiqueta"].value_counts().idxmax()

    filas = []
    for _, r in tabla.iterrows():
        try:
            ic = json.loads(str(r["f1_macro_real_ic95"]))
            ic_txt = f"[{ic[0]:.4f}, {ic[1]:.4f}]"
        except Exception:
            ic_txt = str(r["f1_macro_real_ic95"])
        filas.append({
            "Modelo": r["modelo"],
            "F1 macro sint.": f"{r['f1_macro_sintetico']:.4f}",
            "F1 macro real": f"{r['f1_macro_real']:.4f}",
            "IC 95 % real": ic_txt,
            "Accuracy real": f"{r['accuracy_real']:.4f}",
            "ΔF1 dominio": f"{r['brecha_dominio_f1_macro']:.4f}",
            "ECE": f"{r['ece']:.4f}",
            "Cobertura": f"{r['cobertura_auto']:.1%}",
            "Precisión auto": f"{r['precision_umbral']:.1%}",
        })
    tabla_md = pd.DataFrame(filas).to_markdown(index=False)

    lineas = [
        "# Informe de resultados v6",
        "",
        "Institución Universitaria del Putumayo · Ventanilla Única · "
        "Reentrenamiento del clasificador de PQRS",
        "",
        "## 1. Qué se evaluó",
        "",
        f"- Corpus sintético: {len(pd.read_csv(RAIZ / 'data/sintetico/v1/pqrs_sinteticas_v6.csv', encoding='utf-8-sig'))} registros, 35 clases, generados con OpenSimula (DeepSeek `deepseek-chat`).",
        f"- Particiones: train {len(pd.read_csv(RAIZ / 'data/sintetico/v1/train_v6.csv', encoding='utf-8-sig'))}, "
        f"val {len(pd.read_csv(RAIZ / 'data/sintetico/v1/val_v6.csv', encoding='utf-8-sig'))}, "
        f"test {len(pd.read_csv(RAIZ / 'data/sintetico/v1/test_v6.csv', encoding='utf-8-sig'))}.",
        f"- Prueba real: {len(real)} PQRS anonimizadas que nunca participaron en generación, ajuste ni selección.",
        f"- Semillas: 42, 1337 y 2026. Se reporta media ± IC 95 % entre semillas.",
        "",
        "## 2. Tabla comparativa",
        "",
        tabla_md,
        "",
        f"Baseline mayoritario en real: **{baseline:.3f}** "
        f"(predecir siempre «{clase_base}»).",
        "",
        "## 3. Brecha de dominio",
        "",
        "ΔF1 = F1_sintético − F1_real. Todos los modelos muestran una brecha "
        "grande: el corpus sintético es aprendible (F1 0,76–0,86 en su propia "
        "distribución), pero no representa el dominio real de Ventanilla Única. "
        "Esta brecha es el hallazgo principal, no una anomalía.",
        "",
        "## 4. Cobertura y precisión con umbral 0,6",
        "",
        "El umbral 0,6 fue calibrado sobre la confianza del sintético. En real, "
        "la cobertura automática es alta (hasta 88 % en DistilBETO) pero la "
        "precisión de lo enrutado automáticamente cae a 21–27 %. Conclusión: "
        "**el umbral no es transferible sin recalibrar**; debe ajustarse con las "
        "probabilidades reales (`resultados_v6/real/<modelo>/curva_cobertura_precision.csv`).",
        "",
        "## 5. McNemar (semilla 42, α = 0,05)",
        "",
    ]
    for r in ev["mcnemar"]:
        lineas.append(f"- {r['modelo_a']} vs {r['modelo_b']}: "
                      f"p = {r['p_value']:.4f} ({r['metodo']})")
    lineas += [
        "",
        "## 6. Lectura honesta",
        "",
        "- Ningún modelo alcanza el objetivo de macro-F1 real ≥ 0,50; el mejor "
        "es DistilBETO con 0,149 y accuracy real 0,252, por encima del baseline "
        "de 0,147 pero lejos de un despliegue automático.",
        "- El desempeño relativo se mantiene: transformers > GRU > LSTM > RNN, "
        "consistente entre sintético y real.",
        "- La calibración es pobre (ECE 0,42–0,66): las probabilidades no deben "
        "usarse como confianza operativa sin recalibración (p. ej. temperatura "
        "o isotónica sobre validación real, que aquí no puede usarse porque el "
        "real es solo prueba).",
        "- Las clases con menos de 10 casos reales no admiten F1 por clase; el "
        "detalle está en `resultados_v6/real/<modelo>/reporte_por_clase.json` "
        "con el campo `reportable`.",
        "",
        "## 6.1 Curva de aprendizaje (P9)",
        "",
    ]
    curva_csv = RES / "curva_aprendizaje.csv"
    if curva_csv.exists():
        curva = pd.read_csv(curva_csv)
        lineas += [
            "Proxy DistilBETO, 3 semillas, 8 épocas. Regla del plan §5.4: se "
            "adopta el N más pequeño cuya ganancia sea < 1 punto y cuyo IC 95 % "
            "se solape con el escalón siguiente.",
            "",
            curva.assign(
                n_por_clase=curva["n_por_clase"].astype(int),
                registros_train=curva["registros_train"].astype(int),
            ).to_markdown(index=False, floatfmt=".4f"),
            "",
        ]
        with open(RES / "curva_aprendizaje.json", encoding="utf-8") as f:
            codo = json.load(f).get("codo_n_por_clase")
        lineas += [f"Codo empírico: **N = {codo} por clase** "
                   f"(≈ {int(len(real) and codo*35)} registros sintéticos).", ""]
    lineas += [
        "## 7. Artefactos",
        "",
        "- `modelos_v6/<modelo>/seed_<n>/modelo.pt` (18 checkpoints)",
        "- `resultados_v6/<modelo>/seed_<n>/` (métricas sintéticas e historial)",
        "- `resultados_v6/real/<modelo>/` (matriz de confusión, predicciones, "
        "probabilidades, reporte por clase y curva cobertura-precisión)",
        "- `resultados_v6/tabla_modelos.csv`, `resultados_v6/evaluacion_v6.json`",
        "- `resultados_v6/curva_aprendizaje.csv` y `.png` (P9)",
        "",
        "## 8. Limitaciones declaradas",
        "",
        "- El profesor de OpenSimula es DeepSeek, no Gemini 2.5 Flash (ver ADR-005).",
        "- La auditoría manual de PII (50 registros, doble anotación) sigue pendiente.",
        "- El ruido de etiqueta real (19 grupos duplicados con distinta oficina) "
        "no se corrigió; se reporta como limitación.",
        "- La curva de aprendizaje usa DistilBETO como proxy y un presupuesto "
        "reducido de épocas.",
    ]
    (RES / "informe_resultados.md").write_text("\n".join(lineas), encoding="utf-8")
    print(f"[OK] Informe en {RES / 'informe_resultados.md'}")


if __name__ == "__main__":
    main()
