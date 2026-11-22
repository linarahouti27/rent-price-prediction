from contextlib import asynccontextmanager

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_NAME = "RentPriceModel"  # whatever name you registered it under
MODEL_URI = f"models:/{MODEL_NAME}@production"  # alias syntax, not the deprecated /Production stage

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once, on startup
    ml_models["rent_price_model"] = mlflow.pyfunc.load_model(MODEL_URI)
    yield
    # Runs once, on shutdown (nothing to clean up here, but this is where it'd go)
    ml_models.clear()


app = FastAPI(title="Rent Price Prediction API", lifespan=lifespan)


class RentInput(BaseModel):
    city: str = Field(..., examples=["Rabat"])
    district: str = Field(..., examples=["Agdal"])
    house_type: str = Field(
        ..., examples=["appartement"], description="villa, studio, or appartement"
    )
    number_of_bedrooms: int = Field(..., ge=0, examples=[2])
    number_of_bathrooms: int = Field(..., ge=0, examples=[1])
    house_size: float = Field(..., gt=0, examples=[85.0])


@app.post("/predict")
def predict(payload: RentInput):
    model = ml_models.get("rent_price_model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    df = pd.DataFrame([payload.model_dump()])
    prediction = model.predict(df)
    return {"predicted_price_mad": float(prediction[0])}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "rent_price_model" in ml_models}
