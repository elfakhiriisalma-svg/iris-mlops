# Iris MLOps

Déploiement automatisé d'un système intelligent de classification des fleurs Iris sur Microsoft Azure, avec une chaîne CI/CD MLOps.

TP intégrateur du module Déploiement des systèmes intelligents, EMSI Marrakech, 2026–2027.

## Pipeline

`quality` (Ruff, Black) et `tests` (Pytest) → `sonarqube` (Quality Gate) → `training` (MLflow, F1 ≥ 0,90) → `performance` (JMeter : erreurs ≤ 1 %, P95 ≤ 500 ms) → `deploy` (Azure App Service + smoke tests).

Surveillance : Prometheus et Grafana (`monitoring/`).

## Lancer en local

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt

python -m app.train
uvicorn app.main:app --port 8000
```

Documentation de l'API : http://localhost:8000/docs

## Endpoints

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/` | GET | Accueil |
| `/health` | GET | Vérification du service et du modèle |
| `/predict` | POST | Prédiction |
| `/metrics` | GET | Métriques Prometheus |
| `/docs` | GET | Documentation Swagger |
