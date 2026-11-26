#!/usr/bin/env bash
# Ejecuta el pipeline v6 completo de punta a punta.
# Uso:
#   GEMINI_API_KEY=... bash scripts/run_full_pipeline.sh
#   N=50 bash scripts/run_full_pipeline.sh        # corpus reducido por clase
#   SKIP_GEN=1 bash scripts/run_full_pipeline.sh  # solo entrenar/evaluar
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
export PYTHONPATH="vendor/afterimage${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs/logs
LOG="outputs/logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "== Pipeline v6 inicio $(date -Is) =="
echo "Python: $($PY -V) | GPU: $($PY -c 'import torch;print(torch.cuda.is_available())')"

if [[ "${SKIP_GEN:-0}" != "1" ]]; then
  if [[ "${SIMULA_PROVIDER:-gemini}" == "gemini" ]]; then
    : "${GEMINI_API_KEY:?Falta GEMINI_API_KEY}"
  else
    : "${DEEPSEEK_API_KEY:?Falta DEEPSEEK_API_KEY}"
  fi
  echo "== P3/P4 generación OpenSimula (proveedor: ${SIMULA_PROVIDER:-gemini}) =="
  $PY src/generar_sintetico_afterimage.py --n "${N:-0}" --concurrency "${CONCURRENCY:-1}"
  echo "== P4/P5 conversión y particiones =="
  $PY src/convertir_sintetico_v6.py
fi

echo "== P7 entrenamiento 6 modelos x 3 semillas =="
for semilla in 42 1337 2026; do
  for celda in RNN LSTM GRU; do
    clave=$(echo "$celda" | tr 'A-Z' 'a-z')
    if [[ -f "modelos_v6/$clave/seed_$semilla/modelo.pt" ]]; then
      echo "[skip] $clave seed $semilla"
    else
      $PY pipeline/persona_A_clasicos/modelo_recurrente.py --celda "$celda" --semilla "$semilla"
    fi
  done
  for modelo in distilbert distilbeto albeto; do
    if [[ -f "modelos_v6/$modelo/seed_$semilla/modelo.pt" ]]; then
      echo "[skip] $modelo seed $semilla"
    else
      $PY pipeline/persona_B_transformers/modelo_transformer.py --modelo "$modelo" --semilla "$semilla"
    fi
  done
done

echo "== P8 evaluación sintética + real =="
$PY src/evaluar_v6_completo.py

if [[ "${CURVE:-0}" == "1" ]]; then
  echo "== P9 curva de aprendizaje =="
  $PY src/curva_aprendizaje_v6.py --epocas "${CURVE_EPOCHS:-8}"
fi

echo "== Pipeline v6 fin $(date -Is) =="
echo "Log: $LOG"
