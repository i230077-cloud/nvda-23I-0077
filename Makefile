# Inside the deployment: `docker compose exec app make test` / `make train`
# On the host: `make test` needs requirements-dev.txt installed and `dvc pull` done (data/nvda.csv).
test:
	python -m pytest -q

train:
	python -m src.train $${DATASET_PATH:-data/nvda.csv}
