#!/usr/bin/env bash
set -euo pipefail

MLFLOW_HOST="${MLFLOW_HOST:-127.0.0.1}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"

python -m mlflow ui --host "$MLFLOW_HOST" --port "$MLFLOW_PORT"
