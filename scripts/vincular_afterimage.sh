#!/usr/bin/env bash
# Deja el entorno listo para aumentar el corpus con afterimage/OpenSimula.
# El código ya viene en vendor/afterimage; este script lo instala en modo editable.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"

if [ ! -d vendor/afterimage/afterimage ]; then
  echo "No existe vendor/afterimage. Clonando repositorio..."
  git clone https://github.com/altaidevorg/afterimage.git vendor/afterimage
else
  echo "vendor/afterimage ya está presente."
fi

if [ ! -d .venv ]; then
  python -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e vendor/afterimage

echo "Listo. Exporta GEMINI_API_KEY (o DEEPSEEK_API_KEY) y ejecuta:"
echo "  make smoke && make generar"
