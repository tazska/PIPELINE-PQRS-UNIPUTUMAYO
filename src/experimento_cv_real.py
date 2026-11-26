# -*- coding: utf-8 -*-
"""
experimento_cv_real.py — EXPERIMENTO COMPLEMENTARIO: ENTRENAR CON PQRS REALES
============================================================================
Pregunta: ¿cuánto mejora DistilBETO en las PQRS reales si, además del corpus
sintético, ve una parte de las solicitudes reales durante el entrenamiento?

Diseño (validación cruzada de 5 particiones sobre las 523 PQRS reales):
  * Las 523 PQRS reales se dividen en 5 partes estratificadas por dependencia.
    Las solicitudes con el mismo título y descripción quedan en la misma parte
    (grupos), para que no haya fuga entre entrenamiento y prueba.
  * En cada ronda k:
      - prueba      = parte k (nunca vista en esa ronda)
      - calibración = ~15 % de las otras 4 partes (por grupos)
      - entrenamiento = corpus sintético de entrenamiento + el resto de las
        4 partes, con las PQRS reales repetidas REPETIR_REALES veces para que
        pesen frente a los 5.298 registros sintéticos.
  * Corpus sintético limpiado: se quita el título repetido al inicio de la
    descripción (diferencia de formato con las PQRS reales).
  * Parada temprana sobre la exactitud en el conjunto de calibración (real).
  * Calibración de la confianza con temperature scaling sobre el mismo
    conjunto de calibración; el umbral 0,6 se aplica antes y después.
  * Al final se juntan las predicciones de las 5 partes: cada PQRS real queda
    predicha exactamente una vez por un modelo que no la vio. Las métricas se
    calculan sobre esas 523 predicciones, igual que en evaluar_v6_corregido.py
    (F1 macro sobre las 29 clases con casos reales), así que son comparables.

No modifica nada existente. Escribe en resultados_v6_cv_real/.

Uso (desde la raíz del proyecto, con GPU):
    python src/experimento_cv_real.py
    python src/experimento_cv_real.py --solo-limpieza   # opcional: sin reales,
                                                        # solo sintético limpio
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "pipeline" / "base_compartida"))
sys.path.insert(0, str(RAIZ / "pipeline" / "persona_B_transformers"))
import config                                    # noqa: E402
import preprocessing                             # noqa: E402
from label_encoder import CodificadorOficinas    # noqa: E402
from modelo_transformer import DatasetPQRS, cargar_tokenizer, fijar_semilla  # noqa: E402

MODELO = "distilbeto"
N_PARTES = 5
REPETIR_REALES = 5          # cada PQRS real de entrenamiento se usa 5 veces por época
FRACCION_CALIBRACION = 0.15
EPOCAS_MAX = 10             # con datos reales converge antes; limita el tiempo total
PACIENCIA = 3
UMBRAL = config.UMBRAL_CONFIANZA
SALIDA = Path(config.RUTA_RESULTADOS + "_cv_real")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def limpiar_descripcion_sintetica(titulo, descripcion):
    """Quita el título repetido al inicio de la descripción sintética."""
    d = str(descripcion).strip()
    t = str(titulo).strip()
    d = re.sub(r"^\s*t[íi]tulo\s*:\s*[^\n]*\n+", "", d, flags=re.IGNORECASE)
    if t and d.lower().startswith(t.lower()):
        d = d[len(t):].lstrip(" .:-\n")
    return d if d else str(descripcion).strip()


def textos_de(df, limpiar=False):
    out = []
    for t, d in zip(df[config.COL_TITULO], df[config.COL_DESCRIPCION]):
        if limpiar:
            d = limpiar_descripcion_sintetica(t, d)
        out.append(preprocessing.construir_texto_entrada(t, d))
    return out


def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


# ---------------------------------------------------------------------------
# Entrenamiento de una ronda
# ---------------------------------------------------------------------------
def logits_de(modelo, tokenizer, textos, dispositivo):
    ds = DatasetPQRS(textos, [0] * len(textos), tokenizer)
    dl = DataLoader(ds, batch_size=config.TRANSFORMER["batch_size"], num_workers=2)
    salida = []
    modelo.eval()
    with torch.no_grad():
        for lote in dl:
            o = modelo(input_ids=lote["input_ids"].to(dispositivo),
                       attention_mask=lote["attention_mask"].to(dispositivo))
            salida.append(o.logits.float().cpu())
    return torch.cat(salida).numpy()


def ajustar_temperatura(logits, y):
    """Temperature scaling (Guo et al., 2017) sobre el conjunto de calibración."""
    lg = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=200)
    nll = nn.CrossEntropyLoss()

    def cierre():
        opt.zero_grad()
        perdida = nll(lg / log_t.exp(), yt)
        perdida.backward()
        return perdida

    opt.step(cierre)
    return float(log_t.exp().item())


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def entrenar_ronda(nombre_hf, tokenizer, n_clases, Xtr, ytr, Xcal, ycal, dispositivo, semilla):
    fijar_semilla(semilla)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        nombre_hf, num_labels=n_clases).to(dispositivo)
    p = config.TRANSFORMER
    dl = DataLoader(DatasetPQRS(Xtr, ytr, tokenizer), batch_size=p["batch_size"],
                    shuffle=True, num_workers=4, pin_memory=True)

    conteo = np.bincount(ytr, minlength=n_clases).astype(float)
    pesos = torch.tensor(np.where(conteo > 0, len(ytr) / (n_clases * np.maximum(conteo, 1)), 0.0),
                         dtype=torch.float32).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos)
    opt = torch.optim.AdamW(modelo.parameters(), lr=p["learning_rate"],
                            weight_decay=p["weight_decay"])
    total = len(dl) * EPOCAS_MAX
    plan = get_linear_schedule_with_warmup(opt, int(total * p["warmup_ratio"]), total)

    mejor, sin_mejora, mejor_estado, historial = -1.0, 0, None, []
    for epoca in range(1, EPOCAS_MAX + 1):
        modelo.train()
        perdida_total = 0.0
        for lote in dl:
            opt.zero_grad()
            o = modelo(input_ids=lote["input_ids"].to(dispositivo),
                       attention_mask=lote["attention_mask"].to(dispositivo))
            perdida = criterio(o.logits, lote["labels"].to(dispositivo))
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            plan.step()
            perdida_total += perdida.item()
        acc_cal = accuracy_score(ycal, logits_de(modelo, tokenizer, Xcal, dispositivo).argmax(1))
        historial.append({"epoca": epoca, "perdida": perdida_total / len(dl), "exactitud_cal": float(acc_cal)})
        print(f"  época {epoca:2d} | pérdida {perdida_total / len(dl):.4f} | exactitud calibración {acc_cal:.3f}", flush=True)
        if acc_cal > mejor:
            mejor, sin_mejora = acc_cal, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                print(f"  parada temprana en la época {epoca}")
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, historial


# ---------------------------------------------------------------------------
# Métricas (mismas definiciones que evaluar_v6_corregido.py)
# ---------------------------------------------------------------------------
def ece(conf, aciertos, bins=10):
    total, n = 0.0, len(conf)
    bordes = np.linspace(0, 1, bins + 1)
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum():
            total += m.sum() / n * abs(aciertos[m].mean() - conf[m].mean())
    return float(total)


def metricas(y, probs, clases_reales, clases_sin_datos):
    pred = probs.argmax(1)
    conf = probs.max(1)
    ac = (pred == y).astype(float)
    m = conf >= UMBRAL
    cobertura = float(m.mean())
    precision = float(ac[m].mean()) if m.sum() else 0.0
    top3 = float((np.argsort(-probs, 1)[:, :3] == y[:, None]).any(1).mean())
    curva = []
    for u in np.round(np.arange(0.30, 0.96, 0.05), 2):
        mm = conf >= u
        curva.append({"umbral": float(u), "cobertura": float(mm.mean()),
                      "acierto": float(ac[mm].mean()) if mm.sum() else None})
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro_29": float(f1_score(y, pred, labels=clases_reales, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "ece": ece(conf, ac),
        "confianza_promedio": float(conf.mean()),
        "cobertura_umbral": cobertura,
        "acierto_sobre_umbral": precision,
        "reduccion_tiempo": cobertura * precision,
        "top3": top3,
        "pct_a_clases_sin_datos": float(np.isin(pred, clases_sin_datos).mean()),
        "curva": curva,
    }


def mcnemar_holm_libre(y, pa, pb):
    from scipy.stats import binomtest
    a = (pa == y)
    b = (pb == y)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if (n01 + n10) else 1.0
    return {"solo_original_acierta": n01, "solo_nuevo_acierta": n10, "p_value": float(p)}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--solo-limpieza", action="store_true",
                    help="no usa PQRS reales para entrenar (ablación)")
    args = ap.parse_args()

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo}")
    if dispositivo.type == "cpu":
        print("[AVISO] Sin GPU este experimento tarda muchas horas.")

    cod = CodificadorOficinas().ajustar(config.RUTA_TRAIN)
    n_clases = cod.num_clases
    tr = pd.read_csv(config.RUTA_TRAIN, encoding="utf-8-sig")
    va = pd.read_csv(config.RUTA_VAL, encoding="utf-8-sig")
    real = pd.read_csv(config.RUTA_TEST_REAL, encoding="utf-8-sig")
    real = real[real[config.COL_ETIQUETA].notna()].reset_index(drop=True)

    X_syn = textos_de(tr, limpiar=True)
    y_syn = np.array(cod.transformar(tr[config.COL_ETIQUETA].tolist()))
    X_val_syn = textos_de(va, limpiar=True)
    y_val_syn = np.array(cod.transformar(va[config.COL_ETIQUETA].tolist()))
    X_real = textos_de(real, limpiar=False)
    y_real = np.array(cod.transformar(real[config.COL_ETIQUETA].tolist()))
    grupos = pd.factorize(pd.Series([norm(t) + "||" + norm(d) for t, d in
                           zip(real[config.COL_TITULO], real[config.COL_DESCRIPCION])]))[0]

    clases_reales = sorted(set(y_real.tolist()))
    clases_sin_datos = sorted(set(range(n_clases)) - set(clases_reales))
    print(f"Sintético train={len(X_syn)} | reales={len(X_real)} en {len(clases_reales)} clases "
          f"| grupos={grupos.max() + 1}")

    nombre_hf = config.MODELOS_HF[MODELO]
    tokenizer = cargar_tokenizer(nombre_hf)
    etiqueta = "solo_limpieza" if args.solo_limpieza else "sintetico_mas_reales"
    carpeta = SALIDA / MODELO / etiqueta / f"seed_{args.semilla}"
    carpeta.mkdir(parents=True, exist_ok=True)

    oof_logits = np.zeros((len(X_real), n_clases), dtype=np.float32)
    oof_T = np.ones(len(X_real), dtype=np.float32)
    parte_de = np.full(len(X_real), -1)
    resumen_partes = []

    sgkf = StratifiedGroupKFold(n_splits=N_PARTES, shuffle=True, random_state=args.semilla)
    for k, (idx_resto, idx_prueba) in enumerate(sgkf.split(X_real, y_real, grupos)):
        t0 = time.time()
        print(f"\n=== Parte {k + 1}/{N_PARTES}: prueba={len(idx_prueba)} reales ===", flush=True)
        # calibración: ~15 % del resto, por grupos
        rng = np.random.RandomState(args.semilla + k)
        g_resto = np.unique(grupos[idx_resto])
        g_cal = set(rng.choice(g_resto, int(round(len(g_resto) * FRACCION_CALIBRACION)), replace=False))
        idx_cal = np.array([i for i in idx_resto if grupos[i] in g_cal])
        idx_ent = np.array([i for i in idx_resto if grupos[i] not in g_cal])
        assert not set(grupos[idx_prueba]) & set(grupos[idx_resto]), "fuga entre partes"

        Xcal = [X_real[i] for i in idx_cal]
        ycal = y_real[idx_cal]
        if args.solo_limpieza:
            Xtr, ytr = list(X_syn), y_syn
        else:
            Xtr = list(X_syn) + [X_real[i] for i in idx_ent] * REPETIR_REALES
            ytr = np.concatenate([y_syn] + [y_real[idx_ent]] * REPETIR_REALES)
        print(f"  entrenamiento={len(Xtr)} (reales distintos={0 if args.solo_limpieza else len(idx_ent)}) "
              f"| calibración={len(idx_cal)}")

        modelo, historial = entrenar_ronda(nombre_hf, tokenizer, n_clases, Xtr, ytr,
                                           Xcal, ycal, dispositivo, args.semilla)
        T = ajustar_temperatura(logits_de(modelo, tokenizer, Xcal, dispositivo), ycal)
        lg = logits_de(modelo, tokenizer, [X_real[i] for i in idx_prueba], dispositivo)
        oof_logits[idx_prueba] = lg
        oof_T[idx_prueba] = T
        parte_de[idx_prueba] = k
        acc_k = accuracy_score(y_real[idx_prueba], lg.argmax(1))
        resumen_partes.append({"parte": k + 1, "n_prueba": int(len(idx_prueba)),
                               "n_reales_entrenamiento": 0 if args.solo_limpieza else int(len(idx_ent)),
                               "n_calibracion": int(len(idx_cal)), "temperatura": T,
                               "exactitud_parte": float(acc_k), "historial": historial,
                               "minutos": round((time.time() - t0) / 60, 1)})
        print(f"  exactitud en la parte {k + 1}: {acc_k:.3f} | T={T:.2f} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        del modelo
        torch.cuda.empty_cache()

    assert (parte_de >= 0).all()
    probs_sin = softmax(oof_logits)
    probs_cal = softmax(oof_logits / oof_T[:, None])
    res = {
        "modelo": MODELO, "semilla": args.semilla, "variante": etiqueta,
        "n_reales": int(len(X_real)), "clases_reales": len(clases_reales),
        "repetir_reales": REPETIR_REALES, "epocas_max": EPOCAS_MAX, "paciencia": PACIENCIA,
        "sin_calibrar": metricas(y_real, probs_sin, clases_reales, clases_sin_datos),
        "calibrado": metricas(y_real, probs_cal, clases_reales, clases_sin_datos),
        "partes": resumen_partes,
    }

    # Comparación con el DistilBETO original (misma semilla) sobre las mismas 523 PQRS
    orig = RAIZ / "resultados_v6_corregido" / "real" / MODELO / f"seed_{args.semilla}" / "predicciones_reales.csv"
    if orig.exists():
        po = pd.read_csv(orig, encoding="utf-8-sig")
        if len(po) == len(y_real):
            p_orig = np.array(cod.transformar(po["predicho"].tolist()))
            res["comparacion_original"] = {
                "accuracy_original": float(accuracy_score(y_real, p_orig)),
                "f1_macro_29_original": float(f1_score(y_real, p_orig, labels=clases_reales,
                                                       average="macro", zero_division=0)),
                "mcnemar": mcnemar_holm_libre(y_real, p_orig, probs_sin.argmax(1)),
            }

    pd.DataFrame({
        "clase_nombre": [cod.id_a_oficina[i] for i in y_real],
        "predicho": [cod.id_a_oficina[i] for i in probs_sin.argmax(1)],
        "confianza": probs_sin.max(1),
        "confianza_calibrada": probs_cal.max(1),
        "parte": parte_de + 1,
    }).to_csv(carpeta / "predicciones_oof.csv", index=False, encoding="utf-8-sig")
    with open(carpeta / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    s, c = res["sin_calibrar"], res["calibrado"]
    print("\n================ RESUMEN ================")
    print(f"Exactitud          {s['accuracy']:.4f}")
    print(f"F1 macro (29)      {s['f1_macro_29']:.4f}")
    print(f"Top-3              {s['top3']:.4f}")
    print(f"ECE                {s['ece']:.4f} -> calibrado {c['ece']:.4f}")
    print(f"Umbral 0,6 sin calibrar: cobertura {s['cobertura_umbral']:.3f} | acierto {s['acierto_sobre_umbral']:.3f} | reducción {s['reduccion_tiempo']:.3f}")
    print(f"Umbral 0,6 calibrado:    cobertura {c['cobertura_umbral']:.3f} | acierto {c['acierto_sobre_umbral']:.3f} | reducción {c['reduccion_tiempo']:.3f}")
    if "comparacion_original" in res:
        o = res["comparacion_original"]
        print(f"Original (sin reales): exactitud {o['accuracy_original']:.4f} | F1 macro {o['f1_macro_29_original']:.4f} | McNemar p={o['mcnemar']['p_value']:.4g}")
    print(f"[OK] {carpeta}")


if __name__ == "__main__":
    main()
