# preprocess.py
import sys
import subprocess

# ----------------------------
# 1️⃣ Ensure NLTK is installed
# ----------------------------
try:
    import nltk
except ModuleNotFoundError:
    print("NLTK not found. Installing...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "nltk"])
    import nltk

# ----------------------------
# 2️⃣ Download required datasets
# ----------------------------
nltk_packages = ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]
for pkg in nltk_packages:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg)

# ----------------------------
# 3️⃣ Other imports
# ----------------------------
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ----------------------------
# 4️⃣ Initialize tools
# ----------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ----------------------------
# 5️⃣ Text cleaning function
# ----------------------------
def clean_text(text):
    """
    Cleans the input text:
    - Lowercase
    - Remove URLs, mentions, hashtags, numbers, special chars
    - Remove stopwords
    - Lemmatize words
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # URLs
    text = re.sub(r"@\w+", "", text)                       # mentions
    text = re.sub(r"#\w+", "", text)                       # hashtags
    text = re.sub(r"[^a-z\s]", "", text)                  # remove non-letters
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)
