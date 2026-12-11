# Customer Support NLP Chatbot (NLTK + Scikit-Learn)

A lightweight, UI-agnostic customer support chatbot built with **NLTK** and **Scikit-Learn**. Designed for small businesses to automate common customer queries across 27 support intents with typo handling, out-of-scope fallback guardrails, and multi-turn slot filling.

## Key Features
- **NLTK Preprocessing Pipeline:** Regex placeholder cleanup, tokenization, custom stopword filtering (retaining intent-critical question/negation words), POS tagging, and POS-aware WordNet lemmatization.
- **Typo-Resilient Feature Extraction:** Combines word Bag-of-Words (`1–2` n-grams) with character n-grams (`3–5` char_wb) via `FeatureUnion` so misspelled queries (e.g., *"wherts is my order?"*) still resolve accurately.
- **Model Comparison:** Benchmarked **Multinomial Naive Bayes** against **Decision Tree** on 24,635 deduplicated customer queries (80/20 stratified split across 27 intents).
- **Decoupled Engine + Multi-Turn State:** `chatbot_engine.py` exposes a standalone `StatefulChatbot` class with regex slot filling (Order ID and Email follow-ups) and out-of-scope fallback detection—plugging cleanly into Gradio, CLI, or any web API.

## Model Benchmark Results
| Model | Test Accuracy | Weighted F1 | Train Time |
| :--- | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | **98.38%** | **0.9838** | **0.13s** |
| Decision Tree | 97.24% | 0.9725 | 0.89s |

## Project Structure
```text
├── chatbot_engine.py   # Reusable NLP pipeline & multi-turn StatefulChatbot
├── train.py            # Training, model comparison, and joblib export
├── app.py              # Gradio chat UI wrapper
├── requirements.txt    # Dependencies
└── README.md
```

## Quickstart
1. **Download the dataset** (`Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`) from [Kaggle](https://www.kaggle.com/datasets/bitext/bitext-gen-ai-chatbot-customer-support-dataset) and place it in the project root.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Train and export the chatbot engine:**
   ```bash
   python train.py
   ```
4. **Launch the Gradio web UI:**
   ```bash
   python app.py
   ```
