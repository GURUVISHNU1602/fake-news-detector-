import re
import joblib

# Load trained model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# ==========================================
# CLEAN TEXT
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\\S+", "", text)

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = re.sub(r"\\s+", " ", text)

    return text.strip()


# ==========================================
# RULE-BASED FAKE SIGNALS
# ==========================================

def detect_fake_patterns(text):

    fake_keywords = [

        "time travel",
        "aliens",
        "invisible",
        "flying sharks",
        "secret government",
        "mind control",
        "teleport",
        "conspiracy",
        "hidden truth",
        "miracle cure",
        "anonymous source",
        "supernatural",
        "unbelievable",
        "shocking",
        "breaking secret",
        "future prediction",
        "glowing penguins",
    ]

    score = 0

    lower = text.lower()

    for word in fake_keywords:

        if word in lower:
            score += 1

    return score


# ==========================================
# PREDICT FUNCTION
# ==========================================

def predict_article(article):

    if len(article.strip()) < 50:

        return {
            "label": "UNKNOWN",
            "headline": "Please paste a longer article.",
            "p_real": 0,
            "p_fake": 0,
            "word_count": 0,
        }

    cleaned = clean_text(article)

    word_count = len(cleaned.split())

    vector = vectorizer.transform([cleaned])

    probs = model.predict_proba(vector)[0]

    p_fake = float(probs[0])
    p_real = float(probs[1])

    # ==========================================
    # APPLY RULE-BASED DETECTION
    # ==========================================

    fake_score = detect_fake_patterns(article)

    if fake_score >= 1:

        p_fake += 0.35
        p_real -= 0.35

    # Clamp values
    p_fake = max(0, min(1, p_fake))
    p_real = max(0, min(1, p_real))

    # Normalize
    total = p_fake + p_real

    p_fake /= total
    p_real /= total

    # ==========================================
    # FINAL LABEL
    # ==========================================

    if p_fake > p_real:
        label = "FAKE NEWS"
    else:
        label = "REAL NEWS"

    return {
        "label": label,
        "p_real": p_real,
        "p_fake": p_fake,
        "word_count": word_count,
    }