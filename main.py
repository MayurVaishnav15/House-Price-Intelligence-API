from fastapi import FastAPI
from fastapi.responses import RedirectResponse
import pickle
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field
from typing import List

# 1. Load the dictionary of models
with open("house_price_model.pkl", "rb") as f:
    all_models = pickle.load(f)

app = FastAPI(title="House Price Intelligence API")

# 2. Define the House structure
class HouseData(BaseModel):
    size_sqft: float = Field(..., gt=499)
    bedrooms: int = Field(..., ge=1, le=6)

class MultipleHouses(BaseModel):
    houses: List[HouseData]

# 3. The Endpoints
@app.get("/")
def home():
    """Redirects to the Swagger UI automatically"""
    return RedirectResponse(url="/docs")

@app.post("/batchPrediction")
def predict(data: MultipleHouses):
    # 1. Prepare data and get batch predictions
    features_df = pd.DataFrame([[h.size_sqft, h.bedrooms] for h in data.houses], columns=["Size", "Beds"])
    
    # Store predictions in a dict of lists: {"ModelName": [price1, price2, ...]}
    all_preds = {name: model.predict(features_df) for name, model in all_models.items()}

    # 2. Professional Mapping: Zip the input houses with their corresponding prediction index
    return {
        "results": [
            {
                "input": f"{h.size_sqft} sqft | {h.bedrooms} beds",
                "predictions": {name: f"${all_preds[name][i]:,.2f}" for name in all_models}
            }
            for i, h in enumerate(data.houses)
        ]
    }
