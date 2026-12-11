import gradio as gr
from chatbot_engine import CustomerSupportChatbot, StatefulChatbot

nlp_bot = CustomerSupportChatbot(model_path="chatbot_engine.joblib")
stateful_bot = StatefulChatbot(nlp_bot)

def chat_with_bot(message, history):
    if not history:
        stateful_bot.reset()
    res = stateful_bot.get_response(message)
    return f"{res['response']}\n\n---\n*Intent: `{res['intent']}` | Confidence: `{res['confidence']*100:.1f}%`*"

demo = gr.ChatInterface(
    fn=chat_with_bot,
    title="Customer Support NLP Chatbot",
    description="NLTK preprocessing + Word/Char Bag-of-Words + Multinomial Naive Bayes with multi-turn slot filling.",
    examples=[
        "wherts is my order?",
        "I want to cancel my order",
        "Can I get a refund for order 77310?",
        "I forgot my login password",
        "What payment methods do you accept?",
        "Who won the cricket match yesterday?"
    ]
)

if __name__ == "__main__":
    demo.launch()
