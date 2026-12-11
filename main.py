
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Mental Health Score Prediction API",
    description="API for predicting Mental Health Scores using Machine Learning",
    version="1.0.0"
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://mental-health-prediction-website.vercel.app"
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained ML pipeline
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Mental_Health_Model.pkl"

model = joblib.load(MODEL_PATH)


# Input features
class MentalHealthInput(BaseModel):

    Age: int
    Gender: str
    Country: str
    Academic_Level: str
    Most_Used_Platform: str
    Purpose_Of_Use: str
    Avg_Daily_Usage_Hours: float
    Daily_Unlocks: int
    Study_Hours: float
    Physical_Activity_Hours: float
    Sleep_Hours_Per_Night: float
    Stress_Level: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Mental Health Prediction API is running!",
        "status": "success"
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: MentalHealthInput):

    # Convert input into dictionary
    input_dict = data.model_dump()

    # Generate group_country
    selected_countries = [
        "Australia",
        "Canada",
        "France",
        "Germany",
        "India",
        "Mexico",
        "Turkey",
        "UK",
        "USA"
    ]

    country = input_dict["Country"]

    if country in selected_countries:
        input_dict["group_country"] = country
    else:
        input_dict["group_country"] = "Other"

    # Convert dictionary into DataFrame
    input_data = pd.DataFrame([input_dict])

    # Generate prediction
    prediction = model.predict(input_data)

    # Return prediction as JSON
    return {
        "status": "success",
        "Predicted_Mental_Health_Score": float(prediction[0])
    }
