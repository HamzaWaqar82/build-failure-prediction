# CI/CD build failure prediction

A random forest model that predicts whether a CI/CD build will fail, packed in a Docker container and run on Kubernetes.

- `train.py` trains the model on `data/cicd_build_training_dataset.csv` and saves `model.pkl`
- `inference.py` reads `/input/data/cicd_build_test_data.csv`, writes `/output/predictions.csv`, then answers requests on port 5000
- `k8s/` holds the PersistentVolume, PersistentVolumeClaim, Deployment and Service

In the data, `build_status` 1 means the build failed and 0 means it succeeded.

## Run it with Docker

```bash
docker build -t build-predictor:1.0 .
docker run --rm -p 5000:5000 build-predictor:1.0
```

## Run it on Minikube

```bash
minikube image load build-predictor:1.0
kubectl apply -f k8s
curl http://$(minikube ip):30095/
```
