#!/usr/bin/env bash
# AquaVita - app de fotos. Rode com:  bash iniciar_mac_linux.sh
cd "$(dirname "$0")"
echo "AquaVita - app de fotos (a primeira vez demora uns minutos: instala o TensorFlow)"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || { echo "Instale o Python 3.12 (python.org) e rode de novo."; exit 1; }
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { echo "Falhou a instalação."; rm -rf .venv; exit 1; }
fi
.venv/bin/python -m pip install -q -r requirements.txt   # confere bibliotecas novas (rápido se já tiver tudo)
exec .venv/bin/python app.py
