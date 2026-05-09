import pandas as pd 
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor # The trending/high-performance choice

# Data Generation (Same as before)
np.random.seed(42)
sizes = np.random.randint(500, 35001, 100)
bedrooms = np.random.randint(1, 6, 100)
prices = (sizes * 0.2) + (bedrooms * 50) + np.random.randint(-200, 200, 100)

X = pd.DataFrame({"Size": sizes, "Beds": bedrooms})
y = prices

# Training the 4 Relevant Models
models_to_save = {
    "Linear_Regression": LinearRegression().fit(X.values, y),
    "Random_Forest": RandomForestRegressor(n_estimators=100).fit(X.values, y),
    "Gradient_Boosting": GradientBoostingRegressor().fit(X.values, y),
    "XGBoost": XGBRegressor().fit(X.values, y)
}

# Saving all 4 to your single pickle file
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(models_to_save, f)

print("✅ house_price_model.pkl saved with 4 Industry-Standard models!")
