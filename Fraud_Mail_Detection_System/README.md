# Fraud Mail Detection System

A beginner-friendly Machine Learning + NLP project that classifies email text as:
- `1` = Fraud / phishing-like
- `0` = Legitimate

## Features
- Email text input through Streamlit
- Text preprocessing with NLTK (tokenization, stopword removal, lemmatization)
- TF-IDF vectorization
- Logistic Regression and Linear SVM comparison
- Accuracy, precision, recall and F1-score
- Reusable Scikit-learn pipelines

## Project structure
```text
Fraud_Mail_Detection_System/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── emails.csv
├── models/
│   └── (model is created automatically)
└── src/
    └── model_utils.py
```

## Run on Windows (PowerShell)
Open the project folder in VS Code or terminal, then run:

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use Git Bash:
```bash
source venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

## Dataset format
`data/emails.csv` must have two columns:
- `text`: email subject/body
- `label`: 0 for legitimate, 1 for fraud

The included CSV is a small illustrative starter dataset so the application runs immediately. It is not a production-quality benchmark. For a meaningful project evaluation, replace it with a larger, properly labelled public email dataset and retrain the model.

## Important note
The model is an educational text classifier, not a complete email security product. It does not inspect sender authentication, real URLs, attachments, headers or domain reputation. A "Legitimate" prediction does not guarantee safety.
