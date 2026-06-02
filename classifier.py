import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import numpy as np

TRAINING_DATA = [
    ("my invoice is wrong", "billing"),
    ("i was charged twice", "billing"),
    ("can you explain my bill", "billing"),
    ("payment not processed", "billing"),
    ("refund not received", "refund"),
    ("i want my money back", "refund"),
    ("cancel my subscription", "refund"),
    ("how do i get a refund", "refund"),
    ("the app keeps crashing", "technical"),
    ("i cannot log in", "technical"),
    ("error 500 on the website", "technical"),
    ("feature is not working", "technical"),
    ("my account is locked", "technical"),
    ("password reset not working", "technical"),
    ("what are your business hours", "general"),
    ("how do i contact support", "general"),
    ("do you have a mobile app", "general"),
    ("what plans do you offer", "general"),
    ("how do i update my profile", "general"),
]

URGENCY_KEYWORDS = [
    "urgent", "immediately", "asap", "emergency", "critical",
    "broken", "completely", "cannot", "never", "always failing"
]

RESPONSE_TEMPLATES = {
    "billing": (
        "Thank you for reaching out about a billing concern. "
        "I've flagged your account for our billing team to review within 24 hours. "
        "Could you please share the invoice number or transaction ID so we can investigate faster?"
    ),
    "refund": (
        "I completely understand your concern. Refund requests are typically processed within 5-7 business days. "
        "Could you share your order ID so I can initiate the process immediately?"
    ),
    "technical": (
        "Sorry to hear you're experiencing a technical issue! "
        "Could you tell me which browser/device you're using and share any error messages you see? "
        "Our technical team will prioritise resolving this."
    ),
    "general": (
        "Thanks for getting in touch! I'm happy to help. "
        "Could you provide a bit more detail about what you're looking for so I can point you in the right direction?"
    ),
}

MODEL_PATH = "triage_model.pkl"


def _train_model():
    texts, labels = zip(*TRAINING_DATA)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, C=5))
    ])
    pipeline.fit(texts, labels)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    return pipeline


def _load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return _train_model()


_model = _load_model()


def classify_query(text: str):
    probs = _model.predict_proba([text])[0]
    classes = _model.classes_
    idx = np.argmax(probs)
    return classes[idx], float(probs[idx])


def get_suggested_response(category: str) -> str:
    return RESPONSE_TEMPLATES.get(category, RESPONSE_TEMPLATES["general"])


def is_high_priority(text: str, confidence: float) -> bool:
    text_lower = text.lower()
    has_urgency = any(kw in text_lower for kw in URGENCY_KEYWORDS)
    low_confidence = confidence < 0.55
    return has_urgency or low_confidence
