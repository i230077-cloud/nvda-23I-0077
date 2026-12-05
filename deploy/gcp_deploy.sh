#!/usr/bin/env bash
# Deploys the compose stack to one Google Compute Engine VM.
# Usage:  PROJECT=<gcp-project-id> [ZONE=us-central1-a] [VM=nvda-mlops] ./deploy/gcp_deploy.sh [bundle.tar.gz]
# Needs: gcloud logged in (`gcloud auth login`) with billing enabled on the project. Run from Cloud Shell, Git Bash or WSL.
set -euo pipefail
: "${PROJECT:?set PROJECT=<gcp project id>}"
ZONE="${ZONE:-us-central1-a}"; VM="${VM:-nvda-mlops}"; BUNDLE="${1:-nvda-bundle.tar.gz}"
cd "$(dirname "$0")/.."
[ -f "$BUNDLE" ] || ./deploy/make_bundle.sh
gcloud config set project "$PROJECT" >/dev/null
gcloud services enable compute.googleapis.com

# Only the student API (8000) is opened to the internet. Grafana/Prometheus/MLflow/Alertmanager stay private:
# reach them with `gcloud compute ssh $VM -- -L 3000:localhost:3000 -L 9090:localhost:9090 -L 5000:localhost:5000`.
gcloud compute firewall-rules describe nvda-api >/dev/null 2>&1 || \
  gcloud compute firewall-rules create nvda-api --allow tcp:8000 --target-tags nvda --description "NVDA student API"

gcloud compute instances describe "$VM" --zone "$ZONE" >/dev/null 2>&1 || \
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type e2-standard-2 \
    --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB --tags nvda

echo "waiting for SSH..."; for i in $(seq 1 30); do gcloud compute ssh "$VM" --zone "$ZONE" --command true -q 2>/dev/null && break; sleep 10; done

gcloud compute scp "$BUNDLE" "$VM:~/nvda-bundle.tar.gz" --zone "$ZONE" -q
if [ -f .env ]; then gcloud compute scp .env "$VM:~/nvda.env" --zone "$ZONE" -q; fi
gcloud compute ssh "$VM" --zone "$ZONE" -q --command '
  set -e
  command -v docker >/dev/null || { curl -fsSL https://get.docker.com | sudo sh; }
  mkdir -p ~/nvda && tar -xzf ~/nvda-bundle.tar.gz -C ~/nvda
  [ -f ~/nvda.env ] && install -m 600 ~/nvda.env ~/nvda/.env || cp -n ~/nvda/.env.example ~/nvda/.env
  cd ~/nvda && sudo docker compose up --build -d
  sleep 60; curl -s localhost:8000/ready; echo; sudo docker compose ps --format "{{.Service}} {{.Status}}"'

IP=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format 'get(networkInterfaces[0].accessConfigs[0].natIP)')
echo "Deployed. Student API: http://$IP:8000  (try /health /ready /prediction/latest /agent/status /metrics)"
echo "Teardown when grading is over:  gcloud compute instances delete $VM --zone $ZONE && gcloud compute firewall-rules delete nvda-api"
