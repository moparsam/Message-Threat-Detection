from pathlib import Path
import re
import json
import pandas as pd


# ==============================
# Project Paths
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_SOCIAL_DIR = RAW_DIR / "social"
INTERIM_SOCIAL_DIR = INTERIM_DIR / "social"
PROCESSED_SOCIAL_DIR = PROCESSED_DIR / "social"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
METRICS_DIR = OUTPUTS_DIR / "metrics"

MODEL_DIR = PROJECT_ROOT / "models"


def ensure_project_directories():
    """
    Create required project folders if they do not exist.
    """
    folders = [
        DATA_DIR,
        RAW_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        RAW_SOCIAL_DIR,
        INTERIM_SOCIAL_DIR,
        PROCESSED_SOCIAL_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        METRICS_DIR,
        MODEL_DIR,
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


# ==============================
# Text Cleaning Helpers
# ==============================

def clean_text(text):
    """
    Basic text cleaning function.
    Keeps the message understandable while removing excessive spaces.
    """
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def basic_word_count(text):
    """
    Count words in a simple way.
    """
    text = clean_text(text)
    if text == "":
        return 0
    return len(text.split())


def contains_url(text):
    """
    Detect whether the text contains a URL-like expression.
    """
    text = clean_text(text).lower()
    pattern = r"(http[s]?://|www\.|t\.me/|bit\.ly|tinyurl|linktr\.ee|\.com|\.net|\.org)"
    return int(bool(re.search(pattern, text)))


def contains_phone(text):
    """
    Detect whether the text contains a phone-like expression.
    """
    text = clean_text(text)
    pattern = r"(\+?\d[\d\s\-\(\)]{8,}\d)"
    return int(bool(re.search(pattern, text)))


def contains_email(text):
    """
    Detect whether the text contains an email address.
    """
    text = clean_text(text)
    pattern = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    return int(bool(re.search(pattern, text)))


def contains_iban(text):
    """
    Detect whether the text contains an IBAN-like pattern.
    Especially useful for suspicious financial messages.
    """
    text = clean_text(text).replace(" ", "").upper()
    pattern = r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}"
    return int(bool(re.search(pattern, text)))


def add_basic_text_features(df, text_column="text"):
    """
    Add structural text features used in the ML project.
    """
    df = df.copy()

    df[text_column] = df[text_column].fillna("").astype(str).apply(clean_text)

    df["text_length"] = df[text_column].apply(len)
    df["word_count_basic"] = df[text_column].apply(basic_word_count)
    df["contains_url_token"] = df[text_column].apply(contains_url)
    df["contains_phone_token"] = df[text_column].apply(contains_phone)
    df["contains_email_token"] = df[text_column].apply(contains_email)
    df["contains_iban_token"] = df[text_column].apply(contains_iban)

    return df


# ==============================
# File Helpers
# ==============================

def save_json(data, output_path):
    """
    Save Python object as JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(input_path):
    """
    Load JSON file.
    """
    input_path = Path(input_path)

    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataframe(df, output_path):
    """
    Save DataFrame as CSV.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def safe_filename(name):
    """
    Convert a text into a safe filename.
    """
    name = str(name)
    name = re.sub(r"[^\w\s\-]", "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:80]