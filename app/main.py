from functools import lru_cache

import joblib
from fastapi import FastAPI
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import (
    Instrumentator,
)
from pydantic import BaseModel

app = FastAPI(title="Iris MLOps API")

Instrumentator().instrument(app).expose(app)

PREDICTIONS = Counter(
    "iris_predictions_total",
    "Number of Iris predictions",
    ["classe"],
)


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@lru_cache
def get_model():
    return joblib.load("model.joblib")


def describe_flower(petal_length: float, petal_width: float) -> str:
    """Fonction non testee : ajoutee pour faire echouer le Quality Gate."""
    area = petal_length * petal_width
    ratio = petal_length / petal_width if petal_width else 0.0
    if area < 0.5:
        size = "tres petite"
    elif area < 2:
        size = "petite"
    elif area < 5:
        size = "moyenne"
    elif area < 10:
        size = "grande"
    else:
        size = "tres grande"
    if ratio < 2:
        shape = "large"
    elif ratio < 4:
        shape = "equilibree"
    else:
        shape = "allongee"
    label = f"Fleur {size}, forme {shape}"
    details = []
    details.append(f"surface={area:.2f}")
    details.append(f"ratio={ratio:.2f}")
    if size == "tres grande" and shape == "allongee":
        details.append("profil atypique")
    return label + " (" + ", ".join(details) + ")"


@app.get("/")
def home():
    return {"message": "Iris API"}


@app.get("/health")
def health():
    get_model()
    return {"status": "UP"}


@app.post("/predict")
def predict(data: IrisInput):

    model = get_model()

    features = [
        [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width,
        ]
    ]

    prediction = int(model.predict(features)[0])

    PREDICTIONS.labels(classe=str(prediction)).inc()

    return {"prediction": prediction}
