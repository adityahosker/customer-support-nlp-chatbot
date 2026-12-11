import re
import random
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

KEEP_WORDS = {
    "where", "when", "how", "what", "why", "who",
    "not", "no", "never", "can", "cannot"
}

def ensure_nltk_resources():
    packages = [
        "punkt", "punkt_tab", "stopwords", "wordnet",
        "omw-1.4", "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng"
    ]
    for pkg in packages:
        nltk.download(pkg, quiet=True)

ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS
LEMMATIZER = WordNetLemmatizer()

def _get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def preprocess_text(text):
    text = re.sub(r"\{\{.*?\}\}", " ", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w not in STOP_WORDS and len(w) > 1]
    pos_tags = nltk.pos_tag(filtered)
    lemmas = [LEMMATIZER.lemmatize(w, _get_wordnet_pos(tag)) for w, tag in pos_tags]
    return " ".join(lemmas)

class CustomerSupportChatbot:
    def __init__(self, model_path="chatbot_engine.joblib", confidence_threshold=0.35, company_info=None):
        artifacts = joblib.load(model_path)
        self.model = artifacts["model"]
        self.vectorizer = artifacts["vectorizer"]
        self.domain_vocab = artifacts["domain_vocab"]
        self.response_map = artifacts["response_map"]
        self.confidence_threshold = confidence_threshold
        self.company_info = company_info or {
            "Website URL": "www.yourstore.com",
            "Customer Support Hours": "Mon–Sat, 9 AM – 7 PM",
            "Customer Support Phone Number": "+91-1800-000-0000",
            "Online Company Portal Info": "Account Portal",
            "Client Name": "Customer"
        }

    def _fill_placeholders(self, text):
        for key, value in self.company_info.items():
            text = text.replace(f"{{{{{key}}}}}", value)
        return re.sub(r"\{\{(.*?)\}\}", r"[\1]", text)

    def get_response(self, user_message):
        cleaned = preprocess_text(user_message)
        tokens = cleaned.split()

        if not tokens or not any(t in self.domain_vocab for t in tokens):
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "fallback": True,
                "response": "I'm not sure how to help with that. Please contact our support team for further assistance."
            }

        vec = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(vec)[0]
        best_idx = probs.argmax()
        confidence = float(probs[best_idx])
        predicted_intent = self.model.classes_[best_idx]

        if confidence < self.confidence_threshold:
            return {
                "intent": "fallback",
                "confidence": round(confidence, 4),
                "fallback": True,
                "response": "I'm not completely sure about your request. Let me connect you with a human support agent."
            }

        raw_reply = random.choice(self.response_map[predicted_intent])
        return {
            "intent": predicted_intent,
            "confidence": round(confidence, 4),
            "fallback": False,
            "response": self._fill_placeholders(raw_reply)
        }

class StatefulChatbot:
    def __init__(self, nlp_bot):
        self.nlp_bot = nlp_bot
        self.pending_intent = None
        self.pending_slot = None
        self.slot_requirements = {
            "track_order": ("order_id", "Sure! Please share your **Order ID** (e.g., `ORD-12345`) so I can check your delivery status."),
            "delivery_period": ("order_id", "I can check the estimated delivery date for you. What is your **Order ID**?"),
            "cancel_order": ("order_id", "I can help you cancel your order. Please provide your **Order ID** (e.g., `ORD-12345`)."),
            "get_refund": ("order_id", "I'm sorry for the trouble! Please share your **Order ID** so I can initiate your refund request."),
            "track_refund": ("order_id", "I'd be happy to check your refund status. Could you share your **Order ID**?"),
            "get_invoice": ("order_id", "Please share your **Order ID** and I'll pull up your invoice."),
            "recover_password": ("email", "No problem! Please enter your **registered email address** so I can send a password reset link.")
        }

    def _extract_order_id(self, text):
        match = re.search(r"\b(?:ORD[-#]?)?\d{4,12}\b", text, re.IGNORECASE)
        return match.group(0).upper() if match else None

    def _extract_email(self, text):
        match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)
        return match.group(0) if match else None

    def _fulfill_intent(self, intent, value):
        responses = {
            "track_order": f"Order **{value}** is currently **In Transit** and expected to arrive within 2 business days.",
            "delivery_period": f"Estimated delivery for Order **{value}** is within **3–5 business days** from dispatch.",
            "cancel_order": f"Cancellation request for Order **{value}** has been submitted. Any prepaid amount will be refunded within 5–7 business days.",
            "get_refund": f"Refund request initiated for Order **{value}**. You'll receive an email confirmation shortly.",
            "track_refund": f"The refund for Order **{value}** is **Processed** and should reflect in your account within 2–3 business days.",
            "get_invoice": f"Your invoice for Order **{value}** has been generated and sent to your registered email.",
            "recover_password": f"A password reset link has been sent to **{value}**. Please check your inbox and spam folder."
        }
        return responses.get(intent, f"Thanks! We've logged **{value}** for your request.")

    def reset(self):
        self.pending_intent = None
        self.pending_slot = None

    def get_response(self, user_message):
        msg_lower = user_message.strip().lower()

        if self.pending_slot:
            if msg_lower in {"cancel", "never mind", "nevermind", "stop", "skip"}:
                self.reset()
                return {"intent": "cancelled_flow", "confidence": 1.0, "response": "No problem—cancelled that request. How else can I help?"}

            if self.pending_slot == "order_id":
                order_id = self._extract_order_id(user_message)
                if order_id:
                    intent = self.pending_intent
                    self.reset()
                    return {"intent": f"{intent} (completed)", "confidence": 1.0, "response": self._fulfill_intent(intent, order_id)}
                return {"intent": "awaiting_order_id", "confidence": 1.0, "response": "Please enter a valid 4+ digit Order ID like `ORD-12345` (or type `cancel`)."}

            if self.pending_slot == "email":
                email = self._extract_email(user_message)
                if email:
                    intent = self.pending_intent
                    self.reset()
                    return {"intent": f"{intent} (completed)", "confidence": 1.0, "response": self._fulfill_intent(intent, email)}
                return {"intent": "awaiting_email", "confidence": 1.0, "response": "Please enter a valid email address like `name@example.com` (or type `cancel`)."}

        res = self.nlp_bot.get_response(user_message)
        intent = res["intent"]

        if intent in self.slot_requirements:
            slot_type, prompt_text = self.slot_requirements[intent]
            extracted = self._extract_order_id(user_message) if slot_type == "order_id" else self._extract_email(user_message)
            if extracted:
                return {"intent": f"{intent} (completed)", "confidence": res["confidence"], "response": self._fulfill_intent(intent, extracted)}
            self.pending_intent = intent
            self.pending_slot = slot_type
            return {"intent": intent, "confidence": res["confidence"], "response": prompt_text}

        return res
