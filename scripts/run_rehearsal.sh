#!/usr/bin/env bash
# Full replay rehearsal against the HTTP mock of the instructor API (development only; posts a few alerts to your Slack).
# Runs an isolated compose project (own volumes). Afterwards: docker compose -p nvda-demo --profile demo down
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose stop || true                      # free ports 8000/9090/3000/5000/9093 (main volumes untouched)
export DATA_MODE=replay MARKET_API_URL=http://mock-market:9000 MARKET_API_TOKEN=demo-token SESSION_ID=demo-01
export MOCK_WARMUP_WAIT=60 MOCK_INTERVAL=8 MOCK_WINDOW=6 MOCK_EVENTS=45
docker compose -p nvda-demo --profile demo up -d --build
until curl -sf localhost:8000/ready >/dev/null; do sleep 3; done
until curl -s localhost:9000/_control/summary | grep -q '"phase":"FINISHED"'; do sleep 8; done
sleep 45                                         # let evidence flush and alerts deliver
curl -s localhost:9000/_control/summary          # scoring as the instructor would compute it
