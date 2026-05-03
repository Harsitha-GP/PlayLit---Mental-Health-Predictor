import joblib
import numpy as np
import shap
from preprocess import clean_text

# Load trained model + vectorizer
saved = joblib.load("mental_health_model.pkl")
model = saved["model"]
vectorizer = saved["vectorizer"]

# Get feature names from vectorizer
feature_names = vectorizer.get_feature_names_out()

# Take input post from user
post = input("Enter a social media post: ")
clean_post = clean_text(post)

# Transform input
X_input = vectorizer.transform([clean_post])

# Predict label
pred = model.predict(X_input)[0]
pred_proba = model.predict_proba(X_input)[0]

print(f"\nPrediction: {pred}")
print("Prediction probabilities:")
for label, prob in zip(model.classes_, pred_proba):
    print(f"{label}: {prob:.3f}")

# SHAP explanation
explainer = shap.LinearExplainer(model, vectorizer.transform([""]))  # use empty array as background
shap_values = explainer(X_input)

# Convert SHAP values to 1D array
scores = shap_values.values.flatten()

# Map SHAP values to feature names (truncate to vectorizer size)
top_n = 10
indices = np.argsort(np.abs(scores))[-top_n:][::-1]  # top 10 impactful words

print("\nTop words influencing prediction:")
for i in indices:
    if i < len(feature_names):
        print(f"{feature_names[i]}: {scores[i]:.3f}")
