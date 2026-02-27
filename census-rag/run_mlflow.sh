#!/usr/bin/env bash
# Simple helper to start MLflow UI with overridable host/port.

set -euo pipefail

# Defaults are local-only.
MLFLOW_HOST="${MLFLOW_HOST:-127.0.0.1}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"

# Use python -m so script works even when mlflow executable is not on PATH.
python -m mlflow ui --host "$MLFLOW_HOST" --port "$MLFLOW_PORT"