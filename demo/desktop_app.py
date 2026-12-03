from pathlib import Path
import tkinter as tk
import sys

import joblib
import numpy as np
import customtkinter as ctk


# ==========================================================
# Path Configuration
# ==========================================================

def resource_path(relative_path):
    """
    Works for both normal Python execution and PyInstaller .exe execution.
    When running as .exe, PyInstaller extracts files into sys._MEIPASS.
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


# ==========================================================
# Load Saved Model Files
# ==========================================================

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
except FileNotFoundError as e:
    raise FileNotFoundError(
        "Model files could not be found.\n\n"
        f"Missing file: {e}\n\n"
        "Make sure these files exist:\n"
        "- models/final_linear_svm_text_only_model.pkl\n"
        "- models/tfidf_vectorizer.pkl\n"
        "- models/label_encoder.pkl\n\n"
        "If you are building an .exe, use the PyInstaller command with --add-data."
    )


# ==========================================================
# App Appearance / Custom Theme
# ==========================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

APP_BG = "#09090f"
LEFT_PANEL_BG = "#11111d"
RIGHT_PANEL_BG = "#11111d"
CARD_BG = "#181826"
CARD_DARK = "#0f0f1a"
INPUT_BG = "#070711"

PRIMARY = "#f59e0b"
PRIMARY_HOVER = "#d97706"
SECONDARY = "#8b5cf6"
SECONDARY_DARK = "#5b21b6"

TEXT_MAIN = "#fafaf9"
TEXT_SOFT = "#d6d3d1"
TEXT_MUTED = "#a8a29e"
BORDER = "#29293a"

GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"
VIOLET = "#a855f7"

FONT_MAIN = "Bahnschrift"
FONT_ALT = "Segoe UI"


CLASS_INFO = {
    "normal": {
        "title": "NORMAL MESSAGE",
        "risk": "LOW RISK",
        "color": GREEN,
        "emoji": "✓",
        "description_en": "The message appears to be safe or regular communication.",
        "description_tr": "Mesaj güvenli veya normal bir iletişim örüntüsüne benziyor.",
        "action_en": "No immediate security action is required.",
        "action_tr": "Acil bir güvenlik işlemi gerekli değildir.",
    },
    "spam": {
        "title": "SPAM MESSAGE",
        "risk": "MEDIUM RISK",
        "color": AMBER,
        "emoji": "!",
        "description_en": "The message appears to contain promotional or unwanted content.",
        "description_tr": "Mesaj reklam, kampanya veya istenmeyen içerik örüntüsü taşıyor.",
        "action_en": "Avoid interacting with unnecessary offers or unknown links.",
        "action_tr": "Gereksiz kampanya veya bilinmeyen bağlantılarla etkileşime girmeyiniz.",
    },
    "phishing": {
        "title": "PHISHING RISK",
        "risk": "HIGH RISK",
        "color": RED,
        "emoji": "X",
        "description_en": "The message may be trying to steal account, password, payment, or identity information.",
        "description_tr": "Mesaj hesap, şifre, ödeme veya kimlik bilgilerini çalmaya yönelik olabilir.",
        "action_en": "Do not click links or share personal information.",
        "action_tr": "Bağlantılara tıklamayınız ve kişisel bilgi paylaşmayınız.",
    },
    "suspicious": {
        "title": "SUSPICIOUS MESSAGE",
        "risk": "MEDIUM-HIGH RISK",
        "color": VIOLET,
        "emoji": "?",
        "description_en": "The message contains suspicious indicators but is not clearly spam or phishing.",
        "description_tr": "Mesaj şüpheli göstergeler taşıyor fakat açık şekilde spam veya phishing değil.",
        "action_en": "Review the message carefully before taking action.",
        "action_tr": "İşlem yapmadan önce mesajı dikkatli şekilde inceleyiniz.",
    },
}


EXAMPLES = {
    "Normal": "Hello, I will attend the meeting tomorrow morning.",
    "Spam": "Congratulations! You won a free prize. Click this link now.",
    "Phishing": "Your bank account has been suspended. Please verify your password immediately.",
    "Turkish Risk": "Hesabınız güvenlik nedeniyle askıya alındı. Şifrenizi doğrulayın.",
    "Social Spam": "Dizi indirme linki için kanala katılın.",
}


# ==========================================================
# Helper Functions
# ==========================================================

def stable_softmax(scores):
    scores = np.array(scores)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()


def estimate_confidence(message_vector, predicted_encoded):
    """
    LinearSVC does not provide probability directly.
    This app estimates confidence from decision_function scores.
    """
    if not hasattr(model, "decision_function"):
        return None

    scores = model.decision_function(message_vector)

    if len(scores.shape) == 2:
        probabilities = stable_softmax(scores[0])
        return float(probabilities[predicted_encoded] * 100)

    return None


def extract_indicators(message):
    lowered = message.lower()

    link_signal = int(
        "http" in lowered
        or "www" in lowered
        or ".com" in lowered
        or "link" in lowered
        or "tıkla" in lowered
    )

    account_signal = int(
        "account" in lowered
        or "hesap" in lowered
        or "password" in lowered
        or "şifre" in lowered
        or "login" in lowered
        or "verify" in lowered
        or "doğrula" in lowered
    )

    money_signal = int(
        "bank" in lowered
        or "ödeme" in lowered
        or "payment" in lowered
        or "prize" in lowered
        or "kazandınız" in lowered
        or "tl" in lowered
        or "₺" in lowered
    )

    urgency_signal = int(
        "immediately" in lowered
        or "urgent" in lowered
        or "hemen" in lowered
        or "acil" in lowered
        or "now" in lowered
        or "şimdi" in lowered
    )

    return {
        "characters": len(message),
        "words": len(message.split()),
        "link_signal": link_signal,
        "account_signal": account_signal,
        "money_signal": money_signal,
        "urgency_signal": urgency_signal,
    }


def predict_message(message):
    message = message.strip()

    if not message:
        return None

    message_vector = vectorizer.transform([message])
    predicted_encoded = model.predict(message_vector)[0]
    predicted_class = label_encoder.inverse_transform([predicted_encoded])[0]

    confidence = estimate_confidence(message_vector, predicted_encoded)
    confidence_text = f"{confidence:.2f}%" if confidence is not None else "N/A"

    info = CLASS_INFO.get(predicted_class, CLASS_INFO["suspicious"])
    indicators = extract_indicators(message)

    return {
        "predicted_class": predicted_class,
        "confidence": confidence_text,
        "info": info,
        "indicators": indicators,
    }


# ==========================================================
# Desktop App
# ==========================================================

class RiskRadarApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("RiskRadar AI - Message Threat Classifier")
        self.geometry("1320x780")
        self.minsize(1120, 700)

        self.configure(fg_color=APP_BG)

        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)
        self.grid_rowconfigure(0, weight=1)

        self.create_left_panel()
        self.create_center_panel()
        self.create_right_panel()

    # ------------------------------------------------------
    # Left Panel
    # ------------------------------------------------------

    def create_left_panel(self):
        self.left_panel = ctk.CTkFrame(
            self,
            width=300,
            corner_radius=0,
            fg_color=LEFT_PANEL_BG
        )
        self.left_panel.grid(row=0, column=0, sticky="nsew")
        self.left_panel.grid_propagate(False)

        logo_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        logo_frame.pack(fill="x", padx=24, pady=(30, 18))

        logo_box = ctk.CTkFrame(
            logo_frame,
            width=62,
            height=62,
            fg_color=PRIMARY,
            corner_radius=18
        )
        logo_box.pack(side="left")
        logo_box.pack_propagate(False)

        logo_text = ctk.CTkLabel(
            logo_box,
            text="RR",
            font=(FONT_MAIN, 25, "bold"),
            text_color="#111827"
        )
        logo_text.pack(expand=True)

        brand_text_frame = ctk.CTkFrame(logo_frame, fg_color="transparent")
        brand_text_frame.pack(side="left", padx=14)

        title = ctk.CTkLabel(
            brand_text_frame,
            text="RiskRadar AI",
            font=(FONT_MAIN, 30, "bold"),
            text_color=TEXT_MAIN
        )
        title.pack(anchor="w")

        subtitle = ctk.CTkLabel(
            brand_text_frame,
            text="Message Risk Scanner",
            font=(FONT_ALT, 13),
            text_color=TEXT_MUTED
        )
        subtitle.pack(anchor="w")

        self.add_sidebar_section(
            "Final Model",
            [
                "Linear SVM Text-Only",
                "TF-IDF Vectorizer",
                "5000 Features",
                "4-Class Detection"
            ]
        )

        self.add_sidebar_section(
            "Evaluation",
            [
                "Accuracy: 0.961",
                "Weighted F1: 0.961",
                "Macro F1: 0.873",
                "Best DL F1: 0.9515"
            ]
        )

        self.add_sidebar_section(
            "Class Labels",
            [
                "normal",
                "spam",
                "phishing",
                "suspicious"
            ]
        )

        footer_card = ctk.CTkFrame(
            self.left_panel,
            fg_color=CARD_DARK,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )
        footer_card.pack(side="bottom", fill="x", padx=24, pady=24)

        footer = ctk.CTkLabel(
            footer_card,
            text="This desktop demo loads the saved model, vectorizer, and label encoder directly from the project models folder.",
            font=(FONT_ALT, 12),
            text_color=TEXT_MUTED,
            wraplength=220,
            justify="left"
        )
        footer.pack(anchor="w", padx=14, pady=14)

    def add_sidebar_section(self, title, items):
        section_title = ctk.CTkLabel(
            self.left_panel,
            text=title.upper(),
            font=(FONT_MAIN, 13, "bold"),
            text_color=PRIMARY
        )
        section_title.pack(anchor="w", padx=24, pady=(18, 8))

        for item in items:
            chip = ctk.CTkLabel(
                self.left_panel,
                text=item,
                font=(FONT_ALT, 13),
                text_color=TEXT_SOFT,
                fg_color=CARD_DARK,
                corner_radius=12,
                padx=12,
                pady=8
            )
            chip.pack(anchor="w", fill="x", padx=24, pady=4)

    # ------------------------------------------------------
    # Center Panel
    # ------------------------------------------------------

    def create_center_panel(self):
        self.center_panel = ctk.CTkFrame(
            self,
            corner_radius=0,
            fg_color=APP_BG
        )
        self.center_panel.grid(row=0, column=1, sticky="nsew", padx=22, pady=22)

        hero = ctk.CTkFrame(
            self.center_panel,
            fg_color=CARD_BG,
            corner_radius=26,
            border_width=1,
            border_color=BORDER
        )
        hero.pack(fill="x", pady=(0, 18))

        badge = ctk.CTkLabel(
            hero,
            text="OFFLINE AI-POWERED SECURITY CONSOLE",
            font=(FONT_MAIN, 13, "bold"),
            text_color=PRIMARY
        )
        badge.pack(anchor="w", padx=26, pady=(22, 6))

        header_title = ctk.CTkLabel(
            hero,
            text="AI Message Risk Console",
            font=(FONT_MAIN, 32, "bold"),
            text_color=TEXT_MAIN
        )
        header_title.pack(anchor="w", padx=26, pady=(0, 5))

        header_subtitle = ctk.CTkLabel(
            hero,
            text="Analyze SMS, email, and social messages with the saved final machine learning model.",
            font=(FONT_ALT, 14),
            text_color=TEXT_MUTED,
            wraplength=760,
            justify="left"
        )
        header_subtitle.pack(anchor="w", padx=26, pady=(0, 22))

        input_frame = ctk.CTkFrame(
            self.center_panel,
            fg_color=CARD_BG,
            corner_radius=26,
            border_width=1,
            border_color=BORDER
        )
        input_frame.pack(fill="both", expand=True)

        input_header = ctk.CTkFrame(input_frame, fg_color="transparent")
        input_header.pack(fill="x", padx=26, pady=(22, 10))

        input_label = ctk.CTkLabel(
            input_header,
            text="Message Input",
            font=(FONT_MAIN, 18, "bold"),
            text_color=TEXT_MAIN
        )
        input_label.pack(side="left")

        scan_mode = ctk.CTkLabel(
            input_header,
            text="SCAN MODE",
            font=(FONT_MAIN, 12, "bold"),
            text_color="#111827",
            fg_color=PRIMARY,
            corner_radius=10,
            padx=10,
            pady=5
        )
        scan_mode.pack(side="right")

        self.message_box = ctk.CTkTextbox(
            input_frame,
            height=240,
            font=(FONT_ALT, 15),
            fg_color=INPUT_BG,
            text_color=TEXT_MAIN,
            border_width=1,
            border_color=BORDER,
            corner_radius=18
        )
        self.message_box.pack(fill="x", padx=26, pady=(0, 16))

        button_row = ctk.CTkFrame(input_frame, fg_color="transparent")
        button_row.pack(fill="x", padx=26, pady=(0, 18))

        analyze_button = ctk.CTkButton(
            button_row,
            text="Start Risk Analysis",
            font=(FONT_MAIN, 16, "bold"),
            fg_color=PRIMARY,
            hover_color=PRIMARY_HOVER,
            text_color="#111827",
            height=48,
            corner_radius=16,
            command=self.run_analysis
        )
        analyze_button.pack(side="left", fill="x", expand=True, padx=(0, 10))

        clear_button = ctk.CTkButton(
            button_row,
            text="Clear",
            font=(FONT_MAIN, 15, "bold"),
            fg_color=CARD_DARK,
            hover_color="#27273a",
            text_color=TEXT_SOFT,
            height=48,
            width=120,
            corner_radius=16,
            command=self.clear_message
        )
        clear_button.pack(side="left")

        examples_label = ctk.CTkLabel(
            input_frame,
            text="Quick Test Samples",
            font=(FONT_MAIN, 16, "bold"),
            text_color=PRIMARY
        )
        examples_label.pack(anchor="w", padx=26, pady=(4, 10))

        examples_frame = ctk.CTkFrame(input_frame, fg_color="transparent")
        examples_frame.pack(fill="x", padx=26, pady=(0, 22))

        for label, text in EXAMPLES.items():
            btn = ctk.CTkButton(
                examples_frame,
                text=label,
                font=(FONT_ALT, 13, "bold"),
                fg_color=CARD_DARK,
                hover_color="#27273a",
                text_color=TEXT_SOFT,
                height=40,
                corner_radius=14,
                command=lambda t=text: self.load_example(t)
            )
            btn.pack(side="left", padx=(0, 8), pady=4)

    # ------------------------------------------------------
    # Right Panel
    # ------------------------------------------------------

    def create_right_panel(self):
        self.right_panel = ctk.CTkFrame(
            self,
            width=380,
            corner_radius=0,
            fg_color=RIGHT_PANEL_BG
        )
        self.right_panel.grid(row=0, column=2, sticky="nsew")
        self.right_panel.grid_propagate(False)

        result_title = ctk.CTkLabel(
            self.right_panel,
            text="Analysis Output",
            font=(FONT_MAIN, 28, "bold"),
            text_color=TEXT_MAIN
        )
        result_title.pack(anchor="w", padx=24, pady=(30, 8))

        self.status_label = ctk.CTkLabel(
            self.right_panel,
            text="Waiting for input...",
            font=(FONT_ALT, 14),
            text_color=TEXT_MUTED,
            wraplength=320,
            justify="left"
        )
        self.status_label.pack(anchor="w", padx=24, pady=(0, 20))

        self.result_card = ctk.CTkFrame(
            self.right_panel,
            fg_color=CARD_BG,
            corner_radius=24,
            border_width=1,
            border_color=BORDER
        )
        self.result_card.pack(fill="x", padx=24, pady=(0, 18))

        self.icon_label = ctk.CTkLabel(
            self.result_card,
            text="-",
            font=(FONT_MAIN, 54, "bold"),
            text_color=TEXT_MUTED
        )
        self.icon_label.pack(pady=(22, 4))

        self.prediction_label = ctk.CTkLabel(
            self.result_card,
            text="NO RESULT",
            font=(FONT_MAIN, 23, "bold"),
            text_color=TEXT_MAIN
        )
        self.prediction_label.pack(pady=(0, 4))

        self.risk_label = ctk.CTkLabel(
            self.result_card,
            text="Risk: N/A",
            font=(FONT_ALT, 14, "bold"),
            text_color=TEXT_MUTED
        )
        self.risk_label.pack(pady=(0, 20))

        self.confidence_frame = self.create_info_box("Estimated Confidence", "N/A")
        self.class_frame = self.create_info_box("Predicted Class", "N/A")
        self.length_frame = self.create_info_box("Message Length", "N/A")
        self.word_frame = self.create_info_box("Word Count", "N/A")

        self.description_box = ctk.CTkTextbox(
            self.right_panel,
            height=175,
            font=(FONT_ALT, 13),
            fg_color=INPUT_BG,
            text_color=TEXT_SOFT,
            border_width=1,
            border_color=BORDER,
            corner_radius=18
        )
        self.description_box.pack(fill="x", padx=24, pady=(12, 12))
        self.description_box.insert(
            "1.0",
            "The result explanation will be shown here after analysis."
        )
        self.description_box.configure(state="disabled")

    def create_info_box(self, title, value):
        frame = ctk.CTkFrame(
            self.right_panel,
            fg_color=CARD_DARK,
            corner_radius=16,
            border_width=1,
            border_color=BORDER
        )
        frame.pack(fill="x", padx=24, pady=5)

        label = ctk.CTkLabel(
            frame,
            text=title,
            font=(FONT_ALT, 12),
            text_color=TEXT_MUTED
        )
        label.pack(anchor="w", padx=14, pady=(10, 0))

        value_label = ctk.CTkLabel(
            frame,
            text=value,
            font=(FONT_MAIN, 17, "bold"),
            text_color=TEXT_MAIN
        )
        value_label.pack(anchor="w", padx=14, pady=(0, 10))

        frame.value_label = value_label
        return frame

    # ------------------------------------------------------
    # Actions
    # ------------------------------------------------------

    def load_example(self, text):
        self.message_box.delete("1.0", tk.END)
        self.message_box.insert("1.0", text)

    def clear_message(self):
        self.message_box.delete("1.0", tk.END)
        self.reset_result()

    def reset_result(self):
        self.status_label.configure(text="Waiting for input...")
        self.icon_label.configure(text="-", text_color=TEXT_MUTED)
        self.prediction_label.configure(text="NO RESULT", text_color=TEXT_MAIN)
        self.risk_label.configure(text="Risk: N/A", text_color=TEXT_MUTED)
        self.confidence_frame.value_label.configure(text="N/A")
        self.class_frame.value_label.configure(text="N/A")
        self.length_frame.value_label.configure(text="N/A")
        self.word_frame.value_label.configure(text="N/A")

        self.description_box.configure(state="normal")
        self.description_box.delete("1.0", tk.END)
        self.description_box.insert(
            "1.0",
            "The result explanation will be shown here after analysis."
        )
        self.description_box.configure(state="disabled")

    def run_analysis(self):
        message = self.message_box.get("1.0", tk.END).strip()

        if not message:
            self.status_label.configure(text="Please enter a message before analysis.")
            return

        result = predict_message(message)

        if result is None:
            self.status_label.configure(text="Could not analyze the message.")
            return

        info = result["info"]
        color = info["color"]
        indicators = result["indicators"]

        self.status_label.configure(text="Analysis completed successfully.")
        self.icon_label.configure(text=info["emoji"], text_color=color)
        self.prediction_label.configure(text=info["title"], text_color=color)
        self.risk_label.configure(
            text=f"Risk: {info['risk']}",
            text_color=color
        )

        self.confidence_frame.value_label.configure(text=result["confidence"])
        self.class_frame.value_label.configure(text=result["predicted_class"])
        self.length_frame.value_label.configure(text=str(indicators["characters"]))
        self.word_frame.value_label.configure(text=str(indicators["words"]))

        explanation = (
            f"English Description:\n"
            f"{info['description_en']}\n\n"
            f"Türkçe Açıklama:\n"
            f"{info['description_tr']}\n\n"
            f"Recommended Action:\n"
            f"{info['action_en']}\n\n"
            f"Önerilen İşlem:\n"
            f"{info['action_tr']}\n\n"
            f"Technical Signals:\n"
            f"- Link Signal: {indicators['link_signal']}\n"
            f"- Account Terms: {indicators['account_signal']}\n"
            f"- Money Terms: {indicators['money_signal']}\n"
            f"- Urgency Signal: {indicators['urgency_signal']}"
        )

        self.description_box.configure(state="normal")
        self.description_box.delete("1.0", tk.END)
        self.description_box.insert("1.0", explanation)
        self.description_box.configure(state="disabled")


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":
    app = RiskRadarApp()
    app.mainloop()