# 🎭 PlayLit – Mental Health Risk Predictor

## 📌 Overview

**PlayLit** is an AI-powered application that analyzes social media text to detect **mental health risk levels**, particularly signs of suicidal ideation.
It combines **Machine Learning (NLP)** with **LLM-based explanations** to provide both predictions and empathetic insights.

---

## 🎯 Sustainable Development Goal (SDG)

This project aligns with:

**🟢 SDG 3: Good Health and Well-being**

👉 Focus:

* Early detection of mental health risks
* Supporting awareness and intervention through AI

---

## 🚀 Features

* 🧠 **Text Classification**

  * TF-IDF + Logistic Regression model
* ⚠️ **Risk Level Detection**

  * Low / Medium / High risk classification
* 📊 **Confidence Score**
* 🔍 **Explainability**

  * Influential words (model-based)
  * SHAP explanations
* 🤖 **LLM Integration (GenAI)**

  * Generates empathetic explanations and guidance
* 🌐 **Flask API**

  * Model served via REST API
* 🎭 **Streamlit UI**

  * Interactive and user-friendly interface
* 📦 **Docker Support**

  * Fully containerized application

---

## 🧠 Tech Stack

| Category       | Tools        |
| -------------- | ------------ |
| Language       | Python       |
| ML             | Scikit-learn |
| NLP            | NLTK         |
| UI             | Streamlit    |
| API            | Flask        |
| Explainability | SHAP         |
| GenAI          | OpenAI API   |
| Deployment     | Docker       |

---

## 📂 Project Structure

```
PlayLit/
│
├── app.py                  # Streamlit frontend
├── api.py                  # Flask API (model serving)
├── train.py                # Model training
├── predict.py              # CLI prediction
├── explain.py              # SHAP explanation script
├── preprocess.py           # Text preprocessing
│
├── mental_health_model.pkl # Saved ML model
│
├── requirements.txt        # Dependencies
├── run.sh                  # Execution script
├── Dockerfile              # Container setup
│
└── README.md               # Project documentation
```

---

## ⚙️ Installation & Setup

### 🔹 1. Clone Repository

```bash
git clone https://github.com/your-username/playlit.git
cd playlit
```

---

### 🔹 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 🔹 3. Train Model (if not already available)

```bash
python train.py
```

---

### 🔹 4. Run Application

```bash
bash run.sh
```

👉 This will:

* Start Flask API (port 5000)
* Launch Streamlit app (port 8501)

---

## 🌐 Usage

### 🎭 Streamlit UI

Open browser:

```
http://localhost:8501
```

Enter a social media post → Get:

* Prediction
* Risk level
* Explanation
* LLM-generated support message

---

### 🔗 API Usage

**Endpoint:**

```
POST /predict
```

**Request Body:**

```json
{
  "text": "I feel hopeless and tired of life"
}
```

**Response:**

```json
{
  "prediction": "suicide",
  "confidence": 0.87
}
```

---

## 🐳 Docker Deployment

### 🔹 Build Image

```bash
docker build -t playlit .
```

### 🔹 Run Container

```bash
docker run -p 8501:8501 -p 5000:5000 playlit
```

---

## 🔧 Git Version Control

```bash
git init
git add .
git commit -m "Initial commit - PlayLit"
git branch -M main
git remote add origin https://github.com/your-username/playlit.git
git push -u origin main
```

---

## 📊 Model Details

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF (5000 features)
* Dataset: Social media posts (suicide detection)
* Evaluation: Accuracy, Precision, Recall

---

## 🤖 LLM Integration

The system integrates a **Large Language Model (LLM)** to:

* Provide **empathetic explanations**
* Generate **supportive guidance**
* Improve user understanding of predictions

---

## 📈 Future Enhancements

* 🌍 Multilingual support
* 📱 Mobile application
* 🚨 Emergency alert integration
* 🧠 Deep Learning models (BERT, LSTM)
* 🤖 Agentic AI for automated intervention

---

## ⚠️ Disclaimer

This application is **not a medical diagnostic tool**.
It is intended for **educational and research purposes only**.

If someone is in immediate danger, please contact a mental health professional or helpline.

---

## 👩‍💻 Author

**Harsitha**

---

## ⭐ Acknowledgements

* OpenAI (LLM support)
* Scikit-learn
* NLTK
* Streamlit
* Flask

---

## 📜 License

This project is for academic use. You may modify and extend it for research purposes.
