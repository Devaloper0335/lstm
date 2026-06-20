from fastapi import FastAPI
from pydantic import BaseModel
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = load_model("lstm_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "LSTM Sentiment API Running"}

@app.post("/predict")
def predict(data: TextInput):
    sequence = tokenizer.texts_to_sequences([data.text])
    padded = pad_sequences(sequence, maxlen=200)

    prediction = model.predict(padded)[0][0]

    sentiment = "Positive" if prediction > 0.5 else "Negative"

    return {
        "text": data.text,
        "sentiment": sentiment,
        "confidence": float(prediction)
    }