# MLOps (Iris Classifier)

An end-to-end MLOps demo around the classic Iris dataset.

It includes:
- training and evaluation (scikit-learn LogisticRegression)
- a candidate-to-production promotion step based on accuracy
- a FastAPI service that serves the production model
- Docker packaging
- a Helm chart (with optional Argo Rollouts support)
- CI/CD workflows

## What it does

- Input: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`
- Output: predicted species and probability
- Model artifacts:
  - `models/candidate/` (latest trained model and metrics)
  - `models/production/` (model currently served by the API)
  - `models/registry.json` (version and metrics history)

On Iris, this usually lands around 96-97% validation accuracy.

## QuickStart

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python pipeline.py
uvicorn app.main:app --reload --port 8000
```

Test:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "content-type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'

curl http://127.0.0.1:8000/metrics
```

Windows `cmd` one-liner:

```bat
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```

Makefile shortcuts:

```bash
make install
make pipeline
make serve
make test
```

## Docker

```bash
docker build -t mlops-demo:local .
docker run --rm -p 8000:8000 mlops-demo:local
```

```bash
curl http://127.0.0.1:8000/health
```

## Kubernetes (Helm)

The chart is in `charts/mlops-demo/`.

Typical deploy shape (values depend on your cluster):

```bash
helm upgrade --install mlops-prod charts/mlops-demo \
  --namespace mlops-prod --create-namespace \
  -f charts/mlops-demo/values-prod.yaml \
  -f charts/mlops-demo/values-prod-rollouts.yaml \
  --set image.repository=ghcr.io/<you>/mlops-demo \
  --set image.tag=<tag>
```

Inspect:

```bash
kubectl -n mlops-prod get rollout
kubectl -n mlops-prod get pods
```

If you are running a local kind cluster and NodePorts or Ingress are awkward (common on Windows + WSL2), port forward the stable service:

```bash
kubectl -n mlops-prod port-forward svc/mlops-prod-mlops-demo-stable 8000:8000
curl http://127.0.0.1:8000/health
```

## Tests

```bash
pytest
```

- `tests/test_train.py` checks training runs end-to-end and returns reasonable accuracy
- `tests/test_api.py` hits `/health` and `/predict` with FastAPI's test client

## Project structure

```text
app/
  main.py            FastAPI app (/health, /predict, /metrics)
  model.py           loads the production model and runs inference
  schemas.py         request/response models
  data.py            Iris dataset helpers
  train.py           optional training helper
  evaluate.py        evaluation helpers
  utils.py           utility helpers

train/
  train.py           train_and_evaluate() writes models/candidate/

models/
  candidate/         candidate model and metrics.json
  production/        production model and metrics.json
  registry.json      version and metrics history

charts/
  mlops-demo/        Helm chart

tests/
  test_train.py      training sanity check (reasonable accuracy)
  test_api.py        API tests (/health and /predict)

pipeline.py          trains candidate, compares metrics, promotes to production
Dockerfile           container image (runs Uvicorn)
Makefile             convenience commands (install, pipeline, serve, test)
requirements.txt     Python dependencies
sample_request.json  example request body for /predict
```

## Contributing

PRs and issues are welcome. If you're changing behavior, keep tests passing and add coverage where it makes sense.

## License

MIT. See `LICENSE`.
