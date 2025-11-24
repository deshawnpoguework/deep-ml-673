#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python Deep_ML.py --output-dir .
