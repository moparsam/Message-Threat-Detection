from pathlib import Path
import sys
import re
import json
from datetime import datetime

import joblib
import numpy as np
import webview


# ==========================================================
# Resource Path Helper
# ==========================================================

def resource_path(relative_path):
    """
    Works in normal Python mode and PyInstaller .exe mode.
    """
    try:
        base_path = Path(sys._MEIPASS)
    except AttributeError:
        base_path = Path(__file__).resolve().parents[1]

    return base_path / relative_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = resource_path("models/final_linear_svm_text_only_model.pkl")
VECTORIZER_PATH = resource_path("models/tfidf_vectorizer.pkl")
LABEL_ENCODER_PATH = resource_path("models/label_encoder.pkl")

HTML_PATH = Path(__file__).resolve().parent / "ui" / "index.html"


# ==========================================================
# Load Saved ML Objects
# ==========================================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)


# ==========================================================
# User-Facing Safety Profiles
# ==========================================================

SAFETY_PROFILES = {
    "normal": {
        "level": "safe",
        "title": "This message looks safe",
        "short_title": "Safe",
        "badge": "SAFE",
        "risk_percent": 12,
        "risk_text": "Low risk",
        "risk_text_tr": "Düşük risk",
        "main_message": "No obvious danger was detected in this message.",
        "main_message_tr": "Bu mesajda belirgin bir tehlike tespit edilmedi.",
        "recommendations": [
            "You can continue normally.",
            "Still be careful if the sender is unknown.",
            "Do not share sensitive information unless you fully trust the sender."
        ],
        "recommendations_tr": [
            "Normal şekilde devam edebilirsiniz.",
            "Göndereni tanımıyorsanız yine de dikkatli olun.",
            "Gönderene tamamen güvenmiyorsanız hassas bilgi paylaşmayın."
        ]
    },
    "spam": {
        "level": "caution",
        "title": "This message may be unwanted",
        "short_title": "Unwanted",
        "badge": "CAUTION",
        "risk_percent": 55,
        "risk_text": "Medium risk",
        "risk_text_tr": "Orta risk",
        "main_message": "This message may contain advertising, campaign, or unwanted content.",
        "main_message_tr": "Bu mesaj reklam, kampanya veya istenmeyen içerik taşıyor olabilir.",
        "recommendations": [
            "Do not click unknown campaign links.",
            "Do not reply with personal information.",
            "Delete the message if it seems irrelevant."
        ],
        "recommendations_tr": [
            "Bilinmeyen kampanya bağlantılarına tıklamayın.",
            "Kişisel bilgiyle cevap vermeyin.",
            "Alakasız görünüyorsa mesajı silin."
        ]
    },
    "phishing": {
        "level": "danger",
        "title": "This message may be dangerous",
        "short_title": "Dangerous",
        "badge": "DANGER",
        "risk_percent": 88,
        "risk_text": "High risk",
        "risk_text_tr": "Yüksek risk",
        "main_message": "This message may be trying to steal your account, password, payment, or identity information.",
        "main_message_tr": "Bu mesaj hesap, şifre, ödeme veya kimlik bilgilerinizi ele geçirmeye çalışıyor olabilir.",
        "recommendations": [
            "Do not click any link in this message.",
            "Do not enter your password or card information.",
            "Verify the sender using an official website or phone number.",
            "If this is about a bank account, open the official bank app manually."
        ],
        "recommendations_tr": [
            "Bu mesajdaki hiçbir bağlantıya tıklamayın.",
            "Şifre veya kart bilgisi girmeyin.",
            "Göndereni resmi web sitesi veya telefon numarası üzerinden doğrulayın.",
            "Banka hesabıyla ilgiliyse bankanın resmi uygulamasını kendiniz açın."
        ]
    },
    "suspicious": {
        "level": "review",
        "title": "This message needs review",
        "short_title": "Review",
        "badge": "REVIEW",
        "risk_percent": 68,
        "risk_text": "Medium-high risk",
        "risk_text_tr": "Orta-yüksek risk",
        "main_message": "This message has unusual signs. It is not clearly dangerous, but you should be careful.",
        "main_message_tr": "Bu mesajda olağan dışı işaretler var. Açıkça tehlikeli olmayabilir ama dikkatli olunmalı.",
        "recommendations": [
            "Review the message carefully before taking action.",
            "Check whether the sender is trustworthy.",
            "Avoid clicking links if the message creates urgency or pressure."
        ],
        "recommendations_tr": [
            "İşlem yapmadan önce mesajı dikkatlice inceleyin.",
            "Gönderenin güvenilir olup olmadığını kontrol edin.",
            "Mesaj aciliyet veya baskı oluşturuyorsa bağlantılara tıklamayın."
        ]
    },
}


EXAMPLES = {
    "safe": "Hi, I will be at the meeting tomorrow at 10:00.",
    "delivery": "Your package is waiting. Please confirm your address using this link.",
    "bank": "Your bank account has been suspended. Verify your password immediately.",
    "turkish": "Hesabınız güvenlik nedeniyle askıya alındı. Şifrenizi doğrulayın.",
    "promo": "Tebrikler! Özel kampanya kazandınız. Hemen katılmak için linke tıklayın."
}


# ==========================================================
# Helper Functions
# ==========================================================

def stable_softmax(scores):
    scores = np.array(scores, dtype=float)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()


def estimate_confidence(message_vector, predicted_encoded):
    """
    LinearSVC does not provide probability directly.
    Confidence is estimated from decision_function scores.
    """
    if not hasattr(model, "decision_function"):
        return None

    scores = model.decision_function(message_vector)

    if len(scores.shape) == 2:
        probabilities = stable_softmax(scores[0])
        return float(probabilities[predicted_encoded] * 100)

    return None


def detect_warning_signs(message):
    text = message.lower()

    signs = []

    has_link = (
        "http" in text
        or "www" in text
        or ".com" in text
        or ".net" in text
        or "link" in text
        or "tıkla" in text
        or "katıl" in text
    )

    has_account = (
        "account" in text
        or "hesap" in text
        or "login" in text
        or "password" in text
        or "şifre" in text
        or "verify" in text
        or "doğrula" in text
        or "askıya" in text
    )

    has_money = (
        "bank" in text
        or "banka" in text
        or "payment" in text
        or "ödeme" in text
        or "iban" in text
        or "tl" in text
        or "₺" in text
        or "prize" in text
        or "kazandınız" in text
        or "kampanya" in text
    )

    has_urgency = (
        "urgent" in text
        or "immediately" in text
        or "now" in text
        or "hemen" in text
        or "acil" in text
        or "şimdi" in text
    )

    has_phone = bool(re.search(r"(\+?\d[\d\s\-\(\)]{8,}\d)", text))
    has_email = bool(re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text))

    if has_link:
        signs.append({
            "title": "Link or redirect detected",
            "title_tr": "Bağlantı veya yönlendirme tespit edildi",
            "severity": "medium"
        })

    if has_account:
        signs.append({
            "title": "Account or password-related wording",
            "title_tr": "Hesap veya şifreyle ilgili ifade",
            "severity": "high"
        })

    if has_money:
        signs.append({
            "title": "Payment, bank, or prize-related wording",
            "title_tr": "Ödeme, banka veya ödül ile ilgili ifade",
            "severity": "medium"
        })

    if has_urgency:
        signs.append({
            "title": "Urgent language or pressure",
            "title_tr": "Acil dil veya baskı ifadesi",
            "severity": "medium"
        })

    if has_phone:
        signs.append({
            "title": "Phone number detected",
            "title_tr": "Telefon numarası tespit edildi",
            "severity": "low"
        })

    if has_email:
        signs.append({
            "title": "Email address detected",
            "title_tr": "E-posta adresi tespit edildi",
            "severity": "low"
        })

    if not signs:
        signs.append({
            "title": "No obvious warning sign detected",
            "title_tr": "Belirgin bir uyarı işareti tespit edilmedi",
            "severity": "safe"
        })

    return {
        "message_length": len(message),
        "word_count": len(message.split()),
        "signs": signs
    }


def build_check_id():
    return "CHK-" + datetime.now().strftime("%Y%m%d-%H%M%S")


# ==========================================================
# API Bridge
# ==========================================================

class SafeInboxAPI:
    def __init__(self):
        self.history = []

    def check_message(self, message):
        message = str(message).strip()

        if not message:
            return {
                "ok": False,
                "error": "Please paste a message before checking."
            }

        message_vector = vectorizer.transform([message])
        predicted_encoded = model.predict(message_vector)[0]
        predicted_class = label_encoder.inverse_transform([predicted_encoded])[0]

        confidence = estimate_confidence(message_vector, predicted_encoded)
        confidence_value = round(confidence, 2) if confidence is not None else None

        profile = SAFETY_PROFILES.get(predicted_class, SAFETY_PROFILES["suspicious"])
        warning_data = detect_warning_signs(message)

        result = {
            "ok": True,
            "check_id": build_check_id(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "input_preview": message[:110] + ("..." if len(message) > 110 else ""),
            "message": message,
            "category": predicted_class,
            "confidence": confidence_value,
            "profile": profile,
            "warning_data": warning_data,
            "privacy_note": "Your message was analyzed locally on this device."
        }

        self.history.insert(0, {
            "check_id": result["check_id"],
            "time": result["timestamp"],
            "title": profile["short_title"],
            "risk": profile["risk_text"],
            "level": profile["level"],
            "preview": result["input_preview"]
        })

        self.history = self.history[:10]
        return result

    def get_example(self, key):
        return EXAMPLES.get(key, "")

    def get_history(self):
        return self.history

    def clear_history(self):
        self.history = []
        return {"ok": True}

    def save_result(self, result_json):
        try:
            output_dir = PROJECT_ROOT / "outputs" / "safeinbox_results"
            output_dir.mkdir(parents=True, exist_ok=True)

            if isinstance(result_json, str):
                data = json.loads(result_json)
            else:
                data = result_json

            check_id = data.get("check_id", "last_check")
            output_path = output_dir / f"{check_id}.json"

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            return {
                "ok": True,
                "path": str(output_path)
            }

        except Exception as e:
            return {
                "ok": False,
                "error": str(e)
            }


# ==========================================================
# Start Native App
# ==========================================================

if __name__ == "__main__":
    api = SafeInboxAPI()

    window = webview.create_window(
        title="SafeInbox - Private Message Safety Checker",
        url=str(HTML_PATH),
        js_api=api,
        width=430,
        height=820,
        min_size=(390, 720),
        resizable=True
    )

    webview.start(debug=False)