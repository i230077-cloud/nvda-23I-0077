#!/usr/bin/env bash
# Builds nvda-bundle.tar.gz = committed repo (git archive) + the DVC-managed data/nvda.csv.
# .env is NOT included (it holds secrets); gcp_deploy.sh uploads it separately.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/nvda.csv ] || { echo "data/nvda.csv missing - run 'dvc pull' first"; exit 1; }
git archive --format=tar -o nvda-bundle.tar HEAD
tar -rf nvda-bundle.tar data/nvda.csv
gzip -f nvda-bundle.tar
echo "built $(pwd)/nvda-bundle.tar.gz ($(git rev-parse --short HEAD) + data/nvda.csv)"
