# Message Threat Detection — Four-Class NLP Classification

A machine-learning project by **Mohammadparsa Malek** that classifies SMS, email and Telegram/social messages into four categories: **normal, spam, phishing and suspicious**.

## Highlights

- **33,345 messages**: 22,260 Telegram/social, 6,635 email and 4,450 SMS
- **TF-IDF:** 5,000 unigram/bigram features (`ngram_range=(1,2)`)
- **Models compared:** Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest, Decision Tree, and MLP variants
- **Selected model:** text-only Linear SVM — **96.12% accuracy, 96.09% weighted F1 and ~87.3% macro F1** on the project's held-out split
- **Demos:** interactive Gradio application and Flask-based web interface

> **Evaluation note:** SMS labels were original, but email and Telegram/social labels were largely rule-based (weak labels). These metrics describe performance on this constructed dataset, not independently verified real-world threat detection. The final text-only model was selected to reduce possible structural-feature label leakage.

## Tech stack

Python, scikit-learn, TF-IDF, Linear SVM, imbalanced-learn (SMOTE), TensorFlow/Keras, Gradio, Flask, HTML/CSS, Matplotlib, LaTeX.

## Recommended repository structure

```text
message-threat-detection/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
├── notebook/
├── demo/
│   ├── gradio_app.py
│   ├── flask_app.py
│   ├── templates/
│   └── static/
├── models/                   # Upload only if license/size/security allows
├── outputs/                  # Share sanitized figures and metrics
└── report/
    ├── IEEE_two.pdf
    └── rapor.pdf
```

## Setup

The source code and requirements must be copied from the original local project directory. After uploading the real source files:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python demo/gradio_app.py
# Alternatively:
python demo/flask_app.py
```

Confirm the demo commands and model paths against the real source before publishing. Avoid committing raw/private messages, credentials, tokens or copyrighted datasets.

## Evaluation snapshot

| Metric | Final Linear SVM (text only) |
|---|---:|
| Accuracy | 0.9612 |
| Weighted F1 | 0.9609 |
| Macro F1 | ~0.873 |
| Test examples | 6,669 |

**Reference:** See `report/IEEE_two.pdf` and `report/rapor.pdf` for the methodology, class-level scores, ROC/AUC, limitations, and demo screenshots.

## Status

Academic research and prototype demos; not a production security product.
