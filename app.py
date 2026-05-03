import streamlit as st
import joblib
import numpy as np
import random
import os
from openai import OpenAI
from preprocess import clean_text

# -------------------------------
# 🔐 SAFE OPENAI CLIENT SETUP
# -------------------------------
api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    client = OpenAI(api_key=api_key)
else:
    client = None  # fallback mode


# -------------------------------
# 📦 LOAD MODEL
# -------------------------------
saved = joblib.load("mental_health_model.pkl")
model = saved["model"]
vectorizer = saved["vectorizer"]
classes = saved.get("classes", model.classes_)


# -------------------------------
# 🎨 PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="PlayLit - Mental Health Predictor",
    page_icon="🎭",
    layout="wide"
)

st.title("🎭 PlayLit")
st.subheader("Analyze social media posts for mental health risk levels")
st.write("---")


# -------------------------------
# 🤖 LLM / FALLBACK FUNCTION
# -------------------------------
def generate_llm_explanation(text, prediction):
    # 🔁 Fallback if no API key
    if client is None:
        if prediction == "Suicide":
            return (
                "This post indicates emotional distress and potential risk. "
                "It is important to seek support from trusted individuals or professionals."
            )
        else:
            return (
                "This post appears emotionally stable. Maintaining positive habits "
                "and social connections is beneficial."
            )

    prompt = f"""
    A user wrote: "{text}"
    The system predicted: {prediction}
    
    Explain the mental health condition in a simple, empathetic way.
    Give supportive advice (not medical diagnosis).
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

    except Exception:
        return "AI explanation currently unavailable. Please try again later."


# -------------------------------
# ✍️ USER INPUT
# -------------------------------
st.subheader("✍️ Enter Text to Analyze")
user_post = st.text_area("", height=150)


# -------------------------------
# 🔎 ANALYSIS
# -------------------------------
if st.button("🔎 Analyze"):
    if not user_post.strip():
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        cleaned = clean_text(user_post)
        X_input = vectorizer.transform([cleaned])

        # Prediction
        probs = model.predict_proba(X_input)[0]
        pred_class = model.predict(X_input)[0]

        if "suicide" in classes:
            suicide_prob = probs[list(classes).index("suicide")]
        else:
            suicide_prob = 1 - probs[list(classes).index("non-suicide")]

        # Severity & risk
        if suicide_prob < 0.3:
            severity = "Normal"
            final_label = "Non-Suicide"
            risk_level = "Low 🟢"
            explanation = "This post shows minimal risk of suicidal thoughts."
        elif suicide_prob < 0.7:
            severity = "Mild"
            final_label = "Suicide"
            risk_level = "Medium ⚠️"
            explanation = "This post suggests mild suicidal thoughts; attention is advised."
        else:
            severity = "Severe"
            final_label = "Suicide"
            risk_level = "High 🔴"
            explanation = "This post indicates severe suicidal thoughts; immediate support may be needed."

        # -------------------------------
        # 📊 METRICS
        # -------------------------------
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Final Label", final_label)
        col2.metric("Severity Level", severity)
        col3.metric("Risk Level", risk_level)
        col4.metric("Confidence", f"{suicide_prob*100:.1f}%")

        # -------------------------------
        # 📖 RULE-BASED EXPLANATION
        # -------------------------------
        st.markdown(f"**Explanation:** {explanation}")

        quotes = [
            "🌟 Keep going, even the smallest step counts.",
            "💪 You are stronger than you think.",
            "✨ Every day is a new chance to heal.",
            "🌱 Take care of yourself, you deserve it.",
            "💖 Your mental health matters, always."
        ]

        st.markdown(f"**Motivational Quote:** _{random.choice(quotes)}_")
        st.write("---")

        # -------------------------------
        # 🤖 LLM OUTPUT
        # -------------------------------
        with st.spinner("🤖 Generating AI support..."):
            llm_output = generate_llm_explanation(user_post, final_label)

        st.subheader("🤖 AI Support Explanation")
        st.write(llm_output)

        # -------------------------------
        # 🔍 TOP WORDS
        # -------------------------------
        st.subheader("Top Influential Words")

        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_
        input_array = X_input.toarray().flatten()

        # ✅ Handle binary classification safely
        if coefs.shape[0] == 1:
            # Binary case
            if pred_class.lower() == "suicide":
                word_scores = input_array * coefs[0]
            else:
                word_scores = input_array * (-coefs[0])
        else:
            # Multi-class case
            class_index = list(classes).index(pred_class)
            word_scores = input_array * coefs[class_index]

        # ✅ Get top words
        top_indices = word_scores.argsort()[-10:][::-1]
        top_words = [
            (feature_names[i], word_scores[i])
            for i in top_indices if input_array[i] > 0
        ]

        if top_words:
            for word, score in top_words:
                st.markdown(f"- **{word}** : `{score:.3f}`")
        else:
            st.info("No strong influential words detected.")