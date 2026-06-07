import sys
import pathlib

# Add backend directory to sys.path if not present to prevent uvicorn import errors
BASE_DIR = pathlib.Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import pickle

from utils.preprocess import clean_text

app = FastAPI(title="Fake News Detection API")

# -----------------------------------
# PATHS
# -----------------------------------
MODEL_PATH = BASE_DIR / "model" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"
FRONTEND_DIR = BASE_DIR / "frontend"

# -----------------------------------
# CORS
# -----------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    print("Model loaded successfully")

except Exception as e:
    print("Error loading model:", e)
    model = None
    vectorizer = None

# -----------------------------------
# REQUEST / RESPONSE MODELS
# -----------------------------------
class NewsInput(BaseModel):
    text: str = Field(..., min_length=10)

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    message: str

# -----------------------------------
# PREDICTION API
# -----------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict_news(data: NewsInput):

    if model is None or vectorizer is None:
        raise HTTPException(
            status_code=500,
            detail="Model and vectorizer not loaded on the backend. Please train the model first."
        )

    try:
        # Clean input
        cleaned = clean_text(data.text)

        if not cleaned.strip():
            raise ValueError("Input text does not contain any valid alphabetic characters for prediction.")

        # Vectorize
        vector = vectorizer.transform([cleaned])

        # Predict
        prediction = int(model.predict(vector)[0])
        
        # Calculate dynamic confidence using predict_proba()
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vector)[0]
            confidence = float(probabilities[prediction] * 100)
        else:
            # Fallback if the model is not trained/calibrated to output probabilities
            confidence = 100.0

        print("\n==========================")
        print("INPUT:", data.text)
        print("CLEANED:", cleaned)
        print("PREDICTION:", prediction)

        # Dataset Mapping (WELFake)
        # 1 = FAKE
        # 0 = REAL
        if prediction == 1:
            result = "FAKE NEWS"
        else:
            result = "REAL NEWS"

        print("RESULT:", result)
        print("CONFIDENCE:", confidence)
        print("==========================\n")

        return {
            "prediction": result,
            "confidence": round(confidence, 2),
            "message": "Analysis complete"
        }

    except Exception as e:
        print("Prediction Error:", e)
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# -----------------------------------
# ROUTES
# -----------------------------------
@app.get("/")
def open_login():
    return FileResponse(str(FRONTEND_DIR / "login.html"))

@app.get("/home")
def open_home():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

# -----------------------------------
# STATIC FILES MOUNT (MOUNTED AT LAST)
# -----------------------------------
# Mount static files at '/static' for backward compatibility
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Mount static files at '/' so relative paths like 'style.css' and 'app.js' work
app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend")