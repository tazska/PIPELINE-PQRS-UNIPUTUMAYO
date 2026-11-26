#!/usr/bin/env bash
# Espera a que termine la generación paralela y continúa el pipeline:
# conversión → entrenamiento 6×3 → evaluación → curva.
# Uso:
#   DEEPSEEK_API_KEY=... SIMULA_PROVIDER=deepseek bash scripts/after_generation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
export PYTHONPATH="vendor/afterimage${PYTHONPATH:+:$PYTHONPATH}"
export SIMULA_PROVIDER="${SIMULA_PROVIDER:-deepseek}"
export SIMULA_MODEL="${SIMULA_MODEL:-deepseek-chat}"
LOG="outputs/logs/post_generation.log"
mkdir -p outputs/logs
exec > >(tee -a "$LOG") 2>&1

echo "== Esperando fin de generación $(date -Is) =="
while pgrep -f "scripts/generar_paralelo.sh" >/dev/null || pgrep -f "generar_sintetico_afterimage.py" >/dev/null; do
  sleep 60
done
echo "== Generación finalizada $(date -Is) =="

# Respaldo de modelos bootstrap para no confundirlos con el corpus definitivo
if [[ -d modelos_v6 ]] && [[ ! -d modelos_v6_bootstrap_backup ]]; then
  mv modelos_v6 modelos_v6_bootstrap_backup || true
fi
mkdir -p modelos_v6 resultados_v6

echo "== Conversión y particiones =="
$PY src/convertir_sintetico_v6.py

echo "== Entrenamiento 6 modelos × 3 semillas =="
fallos=0
for semilla in 42 1337 2026; do
  for celda in RNN LSTM GRU; do
    $PY pipeline/persona_A_clasicos/modelo_recurrente.py --celda "$celda" --semilla "$semilla" \
      || { echo "[FALLO] $celda seed $semilla"; fallos=$((fallos+1)); }
  done
  for modelo in distilbert distilbeto albeto; do
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $PY pipeline/persona_B_transformers/modelo_transformer.py --modelo "$modelo" --semilla "$semilla" \
      || { echo "[FALLO] $modelo seed $semilla"; fallos=$((fallos+1)); }
  done
done
echo "== Entrenamiento terminado; corridas fallidas: $fallos =="

echo "== Evaluación sintética + real =="
$PY src/evaluar_v6_completo.py || echo "[FALLO] evaluación"

echo "== Curva de aprendizaje =="
$PY src/curva_aprendizaje_v6.py --epocas "${CURVE_EPOCHS:-8}" || echo "[FALLO] curva"

echo "== Pipeline posterior terminado $(date -Is) =="
