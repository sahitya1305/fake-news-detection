import pickle
import pathlib
import sys

# Set default output encoding to UTF-8 to prevent console printing issues on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Add backend directory to sys.path if not present to prevent import errors
BASE_DIR = pathlib.Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.preprocess import clean_text

MODEL_PATH = BASE_DIR / "model" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
except FileNotFoundError as e:
    print(f"[ERROR] Error loading models: {e}. Please run the training script first.")
    exit(1)

print("[INFO] Models loaded successfully. Starting prediction CLI...\n")

while True:
    try:
        news = input("\nEnter news text (or type exit): ")
    except EOFError:
        break

    if news.lower() == "exit":
        break

    if len(news.strip()) < 10:
        print("[WARNING] Please enter a longer piece of text (at least 10 characters) for accurate analysis.")
        continue

    cleaned = clean_text(news)
    if not cleaned.strip():
        print("[WARNING] Text does not contain enough letters to perform prediction.")
        continue

    vector = vectorizer.transform([cleaned])

    prediction = int(model.predict(vector)[0])
    
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
        confidence = probabilities[prediction] * 100
    else:
        confidence = 100.0

    # Dataset Mapping (WELFake)
    # 1 = FAKE
    # 0 = REAL
    if prediction == 1:
        print(f"Prediction: FAKE NEWS (Confidence: {confidence:.2f}%)")
    else:
        print(f"Prediction: REAL NEWS (Confidence: {confidence:.2f}%)")