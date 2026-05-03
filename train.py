import pandas as pd
import nltk
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from preprocess import clean_text

# Make sure NLTK data is available
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("punkt_tab")

# Load dataset safely
file_path = "C:/Users/HP-Pavillion-Plus/OneDrive/Desktop/PlayLit - Mental Health Predictor/datasets/suicidal_tweet.csv"
try:
    df = pd.read_csv(file_path, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding="latin-1")

print("✅ Dataset loaded successfully!")
print("Columns available:", df.columns)

# --- Auto-detect TEXT column ---
possible_texts = ["text", "tweet", "content", "message", "post", "sentence"]
text_col = None
for col in df.columns:
    if col.lower() in possible_texts:
        text_col = col
        break

if text_col is None:
    raise ValueError(f"No text column found! Available columns: {df.columns}")

print(f"📝 Using '{text_col}' as the text column")

# --- Auto-detect LABEL column ---
possible_labels = ["label", "class", "target", "suicide", "category", "is_suicide"]
label_col = None
for col in df.columns:
    if col.lower() in possible_labels:
        label_col = col
        break

if label_col is None:
    raise ValueError(f"No label column found! Available columns: {df.columns}")

print(f"🏷 Using '{label_col}' as the label column")

# 🔹 Drop rows with missing values in text/label
df = df[[text_col, label_col]].dropna()

# Preprocess text
df["clean"] = df[text_col].astype(str).apply(clean_text)

# Features and labels
X = df["clean"]
y = df[label_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)  # 🚀 now no NaN errors

# Predictions
y_pred = model.predict(X_test_tfidf)

# Evaluation
print("🔎 Classification Report:")
print(classification_report(y_test, y_pred))
print("✅ Accuracy:", accuracy_score(y_test, y_pred))


# Save the trained model and vectorizer
joblib.dump({
    "model": model,
    "vectorizer": vectorizer
}, "mental_health_model.pkl")

print("✅ Model and vectorizer saved as 'mental_health_model.pkl'")
