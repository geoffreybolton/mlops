.PHONY: install pipeline train serve test docker-build docker-run helm-install helm-uninstall helm-template

install:
	pip install -r requirements.txt

pipeline:
	python pipeline.py

train:
	python train/train.py

serve:
	uvicorn app.main:app --reload

test:
	pytest -q

docker-build:
	docker build -t mlops-demo:latest .

docker-run:
	docker run --rm -p 8000:8000 mlops-demo:latest

helm-install:
	helm upgrade --install mlops deploy/helm/mlops-demo --namespace mlops --create-namespace

helm-uninstall:
	helm uninstall mlops -n mlops

helm-template:
	helm template mlops deploy/helm/mlops-demo --namespace mlops
