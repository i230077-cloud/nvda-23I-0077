#!/usr/bin/env bash
# Deploys the compose stack to one Azure VM (works with Azure for Students credit). Run in Azure Cloud Shell (az is preinstalled).
# Usage:  [LOCATION=eastus] [SIZE=Standard_B2s] [RG=nvda-mlops-rg] [VM=nvda-mlops] bash deploy/azure_deploy.sh [bundle.tar.gz]
# Student subscriptions restrict regions/sizes: if creation fails, try LOCATION=westeurope / uksouth / centralindia or SIZE=Standard_B2as_v2.
set -euo pipefail
LOCATION="${LOCATION:-eastus}"; SIZE="${SIZE:-Standard_B2s}"; RG="${RG:-nvda-mlops-rg}"; VM="${VM:-nvda-mlops}"
BUNDLE="${1:-nvda-bundle.tar.gz}"; USER_NAME=azureuser
cd "$(dirname "$0")/.."
[ -f "$BUNDLE" ] || { echo "upload $BUNDLE (from deploy/make_bundle.sh) first"; exit 1; }

az group create -n "$RG" -l "$LOCATION" -o none
az vm show -g "$RG" -n "$VM" -o none 2>/dev/null || \
  az vm create -g "$RG" -n "$VM" --image Canonical:ubuntu-24_04-lts:server:latest --size "$SIZE" \
    --admin-username "$USER_NAME" --generate-ssh-keys --os-disk-size-gb 30 --public-ip-sku Standard -o none
# Only the student API (8000) is public. SSH (22) is open by default for administration; Grafana/Prometheus/MLflow stay private:
# reach them with: ssh -L 3000:localhost:3000 -L 9090:localhost:9090 -L 5000:localhost:5000 azureuser@<ip>
az vm open-port -g "$RG" -n "$VM" --port 8000 --priority 1010 -o none
IP=$(az vm show -d -g "$RG" -n "$VM" --query publicIps -o tsv)
SSH="ssh -o StrictHostKeyChecking=accept-new $USER_NAME@$IP"

echo "waiting for SSH on $IP..."; for i in $(seq 1 30); do $SSH true 2>/dev/null && break; sleep 10; done
scp -o StrictHostKeyChecking=accept-new "$BUNDLE" "$USER_NAME@$IP:~/nvda-bundle.tar.gz"
[ -f .env ] && scp "$PWD/.env" "$USER_NAME@$IP:~/nvda.env" || true
$SSH '
  set -e
  command -v docker >/dev/null || { curl -fsSL https://get.docker.com | sudo sh; }
  mkdir -p ~/nvda && tar -xzf ~/nvda-bundle.tar.gz -C ~/nvda
  [ -f ~/nvda.env ] && install -m 600 ~/nvda.env ~/nvda/.env || cp -n ~/nvda/.env.example ~/nvda/.env
  cd ~/nvda && sudo docker compose up --build -d
  sleep 60; curl -s localhost:8000/ready; echo; sudo docker compose ps --format "{{.Service}} {{.Status}}"'

echo "Deployed. Student API: http://$IP:8000  (try /health /ready /prediction/latest /agent/status /metrics)"
echo "Teardown when grading is over:  az group delete -n $RG --yes --no-wait"
