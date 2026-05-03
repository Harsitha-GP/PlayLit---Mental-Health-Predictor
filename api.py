from flask import Flask, request, jsonify
import joblib
from preprocess import clean_text

app = Flask(__name__)

saved = joblib.load("mental_health_model.pkl")
model = saved["model"]
vectorizer = saved["vectorizer"]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text")

    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0].max()

    return jsonify({
        "prediction": str(pred),
        "confidence": float(prob)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)