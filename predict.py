import joblib
import numpy as np
from preprocess import clean_text

# Load trained model
saved = joblib.load("mental_health_model.pkl")
model = saved["model"]
vectorizer = saved["vectorizer"]
classes = saved["classes"]

# --- User Input ---
user_post = input("Enter a social media post: ")

# --- Preprocess ---
cleaned = clean_text(user_post)
X_input = vectorizer.transform([cleaned])

# --- Prediction ---
probs = model.predict_proba(X_input)[0]
pred_class = model.predict(X_input)[0]

print("\n🔎 Prediction Result:")
print(f"Predicted Label: {pred_class}")

# Map probability to severity levels
severity_levels = {0: "Normal", 1: "Mild", 2: "Severe"}

# If your dataset labels are numeric (0,1,2), map them
try:
    severity = severity_levels[int(pred_class)]
except:
    severity = str(pred_class)  # fallback if labels are already strings

print(f"Severity Level: {severity}\n")

# --- Probabilities for all classes ---
print("📊 Class Probabilities:")
for cls, prob in zip(classes, probs):
    print(f"{cls}: {prob:.3f}")

# --- Find top influential words ---
feature_names = np.array(vectorizer.get_feature_names_out())
coefs = model.coef_

# Get the index of predicted class
class_index = list(classes).index(pred_class)

# Multiply input vector by coefficients for importance
input_array = X_input.toarray().flatten()
word_scores = input_array * coefs[class_index]

# Get top words with non-zero contribution
top_indices = word_scores.argsort()[-10:][::-1]
top_words = [(feature_names[i], word_scores[i]) for i in top_indices if input_array[i] > 0]

print("\n📝 Influential Words in Prediction:")
if top_words:
    for word, score in top_words:
        print(f"{word}: {score:.3f}")
else:
    print("No specific words strongly influenced this prediction.")
