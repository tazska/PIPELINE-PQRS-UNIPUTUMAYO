#!/usr/bin/env bash
# Genera el corpus Simula con OpenSimula en paralelo, una clase por proceso.
# Cada clase es independiente y reanudable, así que se puede interrumpir y
# volver a ejecutar sin perder lo ya generado.
#
# Uso:
#   DEEPSEEK_API_KEY=... SIMULA_PROVIDER=deepseek bash scripts/generar_paralelo.sh
#   PAR=3 INNER=3 bash scripts/generar_paralelo.sh
#   CLASES=C01,C05 bash scripts/generar_paralelo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs

PY=".venv/bin/python"
export PYTHONPATH="vendor/afterimage${PYTHONPATH:+:$PYTHONPATH}"
export SIMULA_PROVIDER="${SIMULA_PROVIDER:-deepseek}"
if [[ "$SIMULA_PROVIDER" == "gemini" ]]; then
  : "${GEMINI_API_KEY:?Falta GEMINI_API_KEY}"
else
  : "${DEEPSEEK_API_KEY:?Falta DEEPSEEK_API_KEY}"
fi
export SIMULA_MODEL="${SIMULA_MODEL:-deepseek-chat}"
PAR="${PAR:-4}"
INNER="${INNER:-3}"
N="${N:-0}"

if [[ -n "${CLASES:-}" ]]; then
  lista=$(echo "$CLASES" | tr ',' '\n')
else
  lista=$($PY - <<'EOF'
import pandas as pd
d = pd.read_csv("data/catalogo_oficinas_v6.csv", encoding="utf-8-sig")
d = d.sort_values("n_sintetico_objetivo", ascending=False)
print("\n".join(d.clase_id))
EOF
)
fi

echo "== Generación paralela: P=$PAR, concurrencia interna=$INNER, N=$N =="
echo "$lista" | xargs -P "$PAR" -I{} bash -c '
  cid="{}"
  echo "[$cid] inicio $(date -Is)"
  rc=1
  for intento in 1 2 3 4 5; do
    '"$PY"' src/generar_sintetico_afterimage.py --clases "$cid" --n '"$N"' --concurrency '"$INNER"' \
      >> "outputs/logs/gen_${cid}.log" 2>&1 && { rc=0; break; }
    echo "[$cid] intento $intento falló; reintentando en 30 s $(date -Is)" >> "outputs/logs/gen_${cid}.log"
    sleep 30
  done
  echo "[$cid] fin $(date -Is) rc=$rc"
  exit $rc
'
echo "== Generación terminada $(date -Is) =="
