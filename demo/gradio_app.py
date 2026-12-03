import gradio as gr
import joblib
import numpy as np
from pathlib import Path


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
# Class Information
# ==============================

CLASS_INFO = {
    "normal": {
        "risk": "Low Risk",
        "risk_tr": "Düşük Risk",
        "emoji": "✅",
        "color": "#22c55e",
        "bg": "rgba(34, 197, 94, 0.14)",
        "border": "rgba(34, 197, 94, 0.55)",
        "tr": "Zararsız, günlük veya doğal mesaj.",
        "en": "Harmless, regular, or natural message.",
    },
    "spam": {
        "risk": "Medium Risk",
        "risk_tr": "Orta Risk",
        "emoji": "📢",
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "rgba(245, 158, 11, 0.55)",
        "tr": "Reklam, kampanya, toplu gönderim veya gereksiz mesaj.",
        "en": "Advertisement, campaign, bulk, or unwanted message.",
    },
    "phishing": {
        "risk": "High Risk",
        "risk_tr": "Yüksek Risk",
        "emoji": "🚨",
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "rgba(239, 68, 68, 0.55)",
        "tr": "Hesap, şifre, banka, ödeme veya link üzerinden kandırma riski taşıyan mesaj.",
        "en": "Message with account, password, bank, payment, or link-based deception risk.",
    },
    "suspicious": {
        "risk": "Medium-High Risk",
        "risk_tr": "Orta-Yüksek Risk",
        "emoji": "⚠️",
        "color": "#a855f7",
        "bg": "rgba(168, 85, 247, 0.14)",
        "border": "rgba(168, 85, 247, 0.55)",
        "tr": "Kesin spam/phishing olmayan ama risk göstergeleri taşıyan şüpheli mesaj.",
        "en": "Not clearly spam or phishing, but contains suspicious risk indicators.",
    },
}


# ==============================
# Helper Functions
# ==============================

def softmax(scores):
    scores = np.array(scores)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()


def get_confidence(message_vector, predicted_encoded):
    if not hasattr(model, "decision_function"):
        return None

    decision_scores = model.decision_function(message_vector)

    if len(decision_scores.shape) == 2:
        probabilities = softmax(decision_scores[0])
        return float(probabilities[predicted_encoded] * 100)

    return None


def predict_message(message):
    if message is None or message.strip() == "":
        empty_html = """
        <div class="empty-state">
            <div class="empty-icon">✍️</div>
            <div>
                <h3>Message Required</h3>
                <p>Please enter a message to analyze.</p>
            </div>
        </div>
        """
        return empty_html, "N/A", "N/A", "N/A"

    message = message.strip()

    message_vector = vectorizer.transform([message])
    predicted_encoded = model.predict(message_vector)[0]
    predicted_class = label_encoder.inverse_transform([predicted_encoded])[0]

    confidence = get_confidence(message_vector, predicted_encoded)
    confidence_text = f"{confidence:.2f}%" if confidence is not None else "N/A"

    info = CLASS_INFO.get(predicted_class, CLASS_INFO["suspicious"])

    result_html = f"""
    <div class="result-card" style="
        border: 1px solid {info['border']};
        box-shadow: 0 0 45px {info['bg']};
    ">
        <div class="glow-line" style="background:{info['color']};"></div>

        <div class="result-header">
            <div class="result-icon" style="
                background:{info['bg']};
                border:1px solid {info['border']};
                color:{info['color']};
            ">{info['emoji']}</div>

            <div>
                <div class="result-label" style="color:{info['color']};">
                    {predicted_class.upper()}
                </div>
                <div class="result-risk">
                    {info['risk']} / {info['risk_tr']}
                </div>
            </div>
        </div>

        <div class="confidence-box">
            <span class="confidence-title">Estimated Confidence</span>
            <span class="confidence-value" style="color:{info['color']};">
                {confidence_text}
            </span>
        </div>

        <div class="description-grid">
            <div class="desc-box">
                <h4>Türkçe Açıklama</h4>
                <p>{info['tr']}</p>
            </div>
            <div class="desc-box">
                <h4>English Description</h4>
                <p>{info['en']}</p>
            </div>
        </div>
    </div>
    """

    technical_summary = f"""
Predicted Class: {predicted_class}
Risk Level: {info['risk']}
Estimated Confidence: {confidence_text}
Model: Linear SVM Text-Only
Feature Extraction: TF-IDF
Input Length: {len(message)} characters
"""

    return result_html, predicted_class, info["risk"], technical_summary


# ==============================
# Custom CSS - Full Dark Professional UI
# ==============================

custom_css = """
:root {
    --bg-main: #020617;
    --bg-card: rgba(15, 23, 42, 0.92);
    --bg-card-soft: rgba(30, 41, 59, 0.72);
    --border-soft: rgba(148, 163, 184, 0.22);
    --text-main: #f8fafc;
    --text-soft: #cbd5e1;
    --text-muted: #94a3b8;
    --blue: #38bdf8;
    --purple: #a78bfa;
}

body {
    background:
        radial-gradient(circle at top left, rgba(56, 189, 248, 0.22), transparent 34%),
        radial-gradient(circle at top right, rgba(168, 85, 247, 0.20), transparent 35%),
        linear-gradient(135deg, #020617 0%, #0f172a 48%, #111827 100%) !important;
    color: var(--text-main) !important;
}

.gradio-container {
    max-width: 1220px !important;
    margin: auto !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    color: var(--text-main) !important;
    background: transparent !important;
}

#component-0, .contain, .block, .form {
    background: transparent !important;
}

.hero {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.86));
    border: 1px solid rgba(125, 211, 252, 0.24);
    border-radius: 28px;
    padding: 38px;
    margin-bottom: 24px;
    box-shadow: 0 28px 90px rgba(0, 0, 0, 0.45);
}

.hero::before {
    content: "";
    position: absolute;
    width: 420px;
    height: 420px;
    background: radial-gradient(circle, rgba(56,189,248,0.20), transparent 64%);
    right: -140px;
    top: -160px;
}

.hero h1 {
    position: relative;
    font-size: 44px;
    margin: 0 0 12px 0;
    color: #f8fafc;
    letter-spacing: -0.8px;
}

.hero p {
    position: relative;
    font-size: 17px;
    color: var(--text-soft);
    line-height: 1.75;
    max-width: 920px;
}

.badge-row {
    position: relative;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 20px;
}

.badge {
    background: rgba(14, 165, 233, 0.12);
    color: #e0f2fe;
    border: 1px solid rgba(56, 189, 248, 0.30);
    padding: 9px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
}

.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 22px;
    padding: 22px;
    color: var(--text-main);
    box-shadow: 0 18px 60px rgba(0,0,0,0.25);
}

.info-card h3 {
    margin-top: 0;
    color: #f8fafc;
    font-size: 22px;
}

.info-card ul {
    padding-left: 20px;
}

.info-card li {
    margin-bottom: 10px;
    color: var(--text-soft);
    line-height: 1.45;
}

.info-card b {
    color: #ffffff;
}

.result-card {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(135deg, rgba(15, 23, 42, 0.98), rgba(30, 41, 59, 0.92));
    color: var(--text-main);
    border-radius: 24px;
    padding: 26px;
    margin-top: 6px;
}

.glow-line {
    position: absolute;
    top: 0;
    left: 0;
    height: 5px;
    width: 100%;
    opacity: 0.92;
}

.result-header {
    display: flex;
    align-items: center;
    gap: 18px;
    margin-bottom: 20px;
}

.result-icon {
    width: 62px;
    height: 62px;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 34px;
}

.result-label {
    font-size: 32px;
    font-weight: 900;
    letter-spacing: 0.5px;
}

.result-risk {
    font-size: 15px;
    color: var(--text-soft);
    margin-top: 4px;
}

.confidence-box {
    background: rgba(2, 6, 23, 0.42);
    border: 1px solid rgba(148, 163, 184, 0.20);
    padding: 15px 17px;
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    margin-bottom: 18px;
}

.confidence-title {
    color: var(--text-soft);
    font-weight: 700;
}

.confidence-value {
    font-weight: 900;
}

.description-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
}

.desc-box {
    background: rgba(2, 6, 23, 0.34);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 16px;
}

.desc-box h4 {
    margin-top: 0;
    margin-bottom: 8px;
    color: #f8fafc;
}

.desc-box p {
    color: var(--text-soft);
    line-height: 1.55;
}

.empty-state {
    display: flex;
    gap: 14px;
    align-items: center;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #ffedd5;
    border-radius: 20px;
    padding: 22px;
}

.empty-state h3 {
    margin: 0 0 5px 0;
    color: #fff7ed;
}

.empty-state p {
    margin: 0;
    color: #fed7aa;
}

.empty-icon {
    font-size: 30px;
}

.footer-note {
    text-align: center;
    color: var(--text-muted);
    font-size: 13px;
    margin-top: 22px;
}

textarea, input {
    background: rgba(2, 6, 23, 0.72) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(148, 163, 184, 0.30) !important;
    border-radius: 16px !important;
}

textarea::placeholder {
    color: #94a3b8 !important;
}

label, .svelte-1gfkn6j, .svelte-1b6s6s {
    color: #e2e8f0 !important;
}

button {
    border-radius: 16px !important;
    font-weight: 800 !important;
}

.prose, .markdown-body {
    color: var(--text-main) !important;
}

@media (max-width: 800px) {
    .description-grid {
        grid-template-columns: 1fr;
    }

    .hero h1 {
        font-size: 32px;
    }
}
"""


# ==============================
# Example Messages
# ==============================

examples = [
    ["Hello, I will attend the meeting tomorrow morning."],
    ["Congratulations! You won a free prize. Click this link now."],
    ["Your bank account has been suspended. Please verify your password immediately."],
    ["This message contains unusual content and may be risky."],
    ["Kampanyadan yararlanmak için hemen linke tıklayın."],
    ["Hesabınız güvenlik nedeniyle askıya alındı. Şifrenizi doğrulayın."],
    ["Dizi indirme linki için kanala katılın."],
]


# ==============================
# Gradio Interface
# ==============================

with gr.Blocks(
    title="Message Threat Detection Demo",
    css=custom_css,
    theme=gr.themes.Base(
        primary_hue="sky",
        neutral_hue="slate",
        font=["Inter", "Segoe UI", "sans-serif"]
    )
) as demo:

    gr.HTML(
        """
        <div class="hero">
            <h1>🛡️ Message Threat Detection Demo</h1>
            <p>
                A professional machine learning demo for classifying text messages into
                <b>normal</b>, <b>spam</b>, <b>phishing</b>, and <b>suspicious</b> categories.
                The final model uses a <b>Linear SVM Text-Only</b> approach with <b>TF-IDF</b> features
                to reduce possible rule leakage risk.
            </p>
            <div class="badge-row">
                <span class="badge">4-Class Classification</span>
                <span class="badge">Linear SVM</span>
                <span class="badge">TF-IDF</span>
                <span class="badge">Text-Only Model</span>
                <span class="badge">Leakage-Aware Evaluation</span>
            </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML(
                """
                <div class="info-card">
                    <h3>Classification Guide</h3>
                    <ul>
                        <li><b>normal:</b> harmless or regular messages</li>
                        <li><b>spam:</b> advertisement, campaign, or unwanted messages</li>
                        <li><b>phishing:</b> account, password, bank, payment, or link-based deception risk</li>
                        <li><b>suspicious:</b> risky but not clearly spam or phishing</li>
                    </ul>
                </div>
                """
            )

            message_input = gr.Textbox(
                label="Enter Message",
                placeholder="Type or paste a message here...",
                lines=8,
                max_lines=12
            )

            analyze_button = gr.Button("Analyze Message", variant="primary", size="lg")

        with gr.Column(scale=1):
            result_output = gr.HTML(label="Prediction Result")

            with gr.Row():
                predicted_class_output = gr.Textbox(
                    label="Predicted Class",
                    interactive=False
                )

                risk_output = gr.Textbox(
                    label="Risk Level",
                    interactive=False
                )

            technical_output = gr.Textbox(
                label="Technical Information",
                interactive=False,
                lines=7
            )

    gr.Examples(
        examples=examples,
        inputs=message_input,
        label="Example Messages"
    )

    analyze_button.click(
        fn=predict_message,
        inputs=message_input,
        outputs=[
            result_output,
            predicted_class_output,
            risk_output,
            technical_output
        ]
    )

    gr.HTML(
        """
        <div class="footer-note">
            Loaded model files:
            <b>final_linear_svm_text_only_model.pkl</b> ·
            <b>tfidf_vectorizer.pkl</b> ·
            <b>label_encoder.pkl</b>
        </div>
        """
    )


if __name__ == "__main__":
    demo.launch()