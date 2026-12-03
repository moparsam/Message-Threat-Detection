from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request


# ==============================
# Path Configuration
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "final_linear_svm_text_only_model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models" / "label_encoder.pkl"


# ==============================
# Load Model Files
# ==============================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)


# ==============================
# Flask App
# ==============================

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static")
)


# ==============================
# Class Metadata
# ==============================

CLASS_DETAILS = {
    "normal": {
        "title": "NORMAL MESSAGE",
        "risk": "Low Risk",
        "risk_tr": "Düşük Risk",
        "status": "Safe communication pattern detected.",
        "status_tr": "Güvenli iletişim örüntüsü tespit edildi.",
        "icon": "✓",
        "theme": "safe",
        "score_label": "SAFE",
        "recommendation": "No immediate action is required.",
        "recommendation_tr": "Acil bir işlem gerekli değildir.",
    },
    "spam": {
        "title": "SPAM MESSAGE",
        "risk": "Medium Risk",
        "risk_tr": "Orta Risk",
        "status": "Promotional or unwanted message pattern detected.",
        "status_tr": "Reklam veya istenmeyen mesaj örüntüsü tespit edildi.",
        "icon": "!",
        "theme": "warning",
        "score_label": "UNWANTED",
        "recommendation": "Review the message before interacting with links or offers.",
        "recommendation_tr": "Bağlantı veya kampanyalarla etkileşime girmeden önce mesajı kontrol ediniz.",
    },
    "phishing": {
        "title": "PHISHING RISK",
        "risk": "High Risk",
        "risk_tr": "Yüksek Risk",
        "status": "Credential, payment, account, or link-based deception risk detected.",
        "status_tr": "Kimlik bilgisi, ödeme, hesap veya bağlantı tabanlı kandırma riski tespit edildi.",
        "icon": "×",
        "theme": "danger",
        "score_label": "THREAT",
        "recommendation": "Do not click links or share personal information.",
        "recommendation_tr": "Bağlantılara tıklamayınız ve kişisel bilgi paylaşmayınız.",
    },
    "suspicious": {
        "title": "SUSPICIOUS MESSAGE",
        "risk": "Medium-High Risk",
        "risk_tr": "Orta-Yüksek Risk",
        "status": "Unusual or suspicious message pattern detected.",
        "status_tr": "Olağan dışı veya şüpheli mesaj örüntüsü tespit edildi.",
        "icon": "?",
        "theme": "suspicious",
        "score_label": "REVIEW",
        "recommendation": "Manually review the message before taking action.",
        "recommendation_tr": "İşlem yapmadan önce mesajı manuel olarak inceleyiniz.",
    },
}


EXAMPLE_MESSAGES = [
    {
        "label": "Normal",
        "text": "Hello, I will attend the meeting tomorrow morning."
    },
    {
        "label": "Spam",
        "text": "Congratulations! You won a free prize. Click this link now."
    },
    {
        "label": "Phishing",
        "text": "Your bank account has been suspended. Please verify your password immediately."
    },
    {
        "label": "Turkish Risk",
        "text": "Hesabınız güvenlik nedeniyle askıya alındı. Şifrenizi doğrulayın."
    },
    {
        "label": "Social Spam",
        "text": "Dizi indirme linki için kanala katılın."
    },
]


# ==============================
# Helper Functions
# ==============================

def stable_softmax(scores):
    scores = np.array(scores)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()


def estimate_confidence(message_vector, predicted_encoded):
    """
    LinearSVC does not provide probability directly.
    Confidence is estimated by applying softmax to decision_function scores.
    """
    if not hasattr(model, "decision_function"):
        return None

    scores = model.decision_function(message_vector)

    if len(scores.shape) == 2:
        probabilities = stable_softmax(scores[0])
        return float(probabilities[predicted_encoded] * 100)

    return None


def extract_demo_indicators(message):
    """
    Lightweight indicators for demo display only.
    These are not used by the final model prediction.
    """
    lowered = message.lower()

    indicators = {
        "contains_link_like_text": int(
            "http" in lowered or "www" in lowered or ".com" in lowered or "link" in lowered or "tıkla" in lowered
        ),
        "contains_account_terms": int(
            "account" in lowered or "hesap" in lowered or "login" in lowered or "şifre" in lowered or "password" in lowered
        ),
        "contains_money_terms": int(
            "bank" in lowered or "ödeme" in lowered or "payment" in lowered or "prize" in lowered or "kazandınız" in lowered
        ),
        "message_length": len(message),
        "word_count": len(message.split())
    }

    return indicators


def predict_message(message):
    message = message.strip()

    message_vector = vectorizer.transform([message])
    predicted_encoded = model.predict(message_vector)[0]
    predicted_class = label_encoder.inverse_transform([predicted_encoded])[0]

    confidence = estimate_confidence(message_vector, predicted_encoded)
    confidence_text = f"{confidence:.2f}%" if confidence is not None else "N/A"

    details = CLASS_DETAILS.get(predicted_class, CLASS_DETAILS["suspicious"])
    indicators = extract_demo_indicators(message)

    return {
        "predicted_class": predicted_class,
        "title": details["title"],
        "risk": details["risk"],
        "risk_tr": details["risk_tr"],
        "status": details["status"],
        "status_tr": details["status_tr"],
        "icon": details["icon"],
        "theme": details["theme"],
        "score_label": details["score_label"],
        "recommendation": details["recommendation"],
        "recommendation_tr": details["recommendation_tr"],
        "confidence": confidence_text,
        "message_length": indicators["message_length"],
        "word_count": indicators["word_count"],
        "contains_link_like_text": indicators["contains_link_like_text"],
        "contains_account_terms": indicators["contains_account_terms"],
        "contains_money_terms": indicators["contains_money_terms"],
    }


# ==============================
# Routes
# ==============================

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()

        if message:
            result = predict_message(message)
        else:
            result = {
                "predicted_class": "N/A",
                "title": "NO INPUT",
                "risk": "N/A",
                "risk_tr": "N/A",
                "status": "No message was submitted.",
                "status_tr": "Analiz için mesaj girilmedi.",
                "icon": "-",
                "theme": "empty",
                "score_label": "WAITING",
                "recommendation": "Please enter a message.",
                "recommendation_tr": "Lütfen bir mesaj giriniz.",
                "confidence": "N/A",
                "message_length": 0,
                "word_count": 0,
                "contains_link_like_text": 0,
                "contains_account_terms": 0,
                "contains_money_terms": 0,
            }

    return render_template(
        "index.html",
        result=result,
        message=message,
        examples=EXAMPLE_MESSAGES
    )


if __name__ == "__main__":
    app.run(debug=True)