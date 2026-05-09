🏠 House Price Intelligence API

## 🌐 Live Demo
> **Try it now on your phone/Pc !**  
> 👉 Click here for Interactive API Docs => https://house-price-intelligence-api.onrender.com

---
A production-ready Inference Engine that predicts house prices by evaluating inputs against four different machine learning models simultaneously. This project demonstrates how to bridge the gap between Data Science (Model Training) and Software Engineering (API Deployment).
🎯 The Problem

Often, a single ML model doesn't tell the whole story. This API solves that by providing a Unified Comparison—running a single input through multiple algorithms to see how different logic (Linear vs. Boosting vs. Ensembles) interprets the same data.
🚀 Technical Features

Multi-Model Batching: Processes multiple house entries in one request across 4 distinct algorithms.
Model Agnostic Design: Uses a serialized dictionary (Pickle) to load models, making it easy to swap or add new models without changing the API code.

Automated Documentation: Fully compliant with OpenAPI 3.1, providing an interactive Swagger UI for testing.


🤖 Algorithms Included
Linear Regression: For baseline statistical accuracy.
Random Forest: For robust, non-linear ensemble learning.
Gradient Boosting: For sequential error correction.
XGBoost: For high-performance, industry-standard efficiency.


🛠️ Tech Stack
Language: Python 3.11
Web Framework: FastAPI + Uvicorn
Machine Learning: Scikit-Learn, XGBoost
Data Science: Pandas, NumPy
