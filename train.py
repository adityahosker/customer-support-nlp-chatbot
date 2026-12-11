import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
from chatbot_engine import preprocess_text, KEEP_WORDS

DATASET_PATH = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
OUTPUT_MODEL_PATH = "chatbot_engine.joblib"

def main():
    print("1. Loading and deduplicating dataset...")
    df = pd.read_csv(DATASET_PATH)[["instruction", "intent", "response"]].copy()
    df.columns = ["text", "label", "answer"]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    print(f"2. Preprocessing {len(df)} unique queries with NLTK...")
    df["clean_text"] = df["text"].apply(preprocess_text)
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.20, random_state=42, stratify=df["label"]
    )

    bow = CountVectorizer(ngram_range=(1, 2), min_df=2)
    X_train_bow = bow.fit_transform(X_train)
    X_test_bow = bow.transform(X_test)

    for name, clf in [
        ("Multinomial Naive Bayes", MultinomialNB()),
        ("Decision Tree", DecisionTreeClassifier(random_state=42))
    ]:
        start = time.time()
        clf.fit(X_train_bow, y_train)
        preds = clf.predict(X_test_bow)
        print(f"  {name:25} | Acc: {accuracy_score(y_test, preds)*100:.2f}% | "
              f"F1: {f1_score(y_test, preds, average='weighted'):.4f} | Time: {time.time()-start:.2f}s")

    print("\n3. Training final typo-resilient Word + Char N-gram Naive Bayes engine...")
    word_vec = CountVectorizer(ngram_range=(1, 2), min_df=2)
    char_vec = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5)
    combined_vec = FeatureUnion([("word", word_vec), ("char", char_vec)])

    X_train_vec = combined_vec.fit_transform(X_train)
    X_test_vec = combined_vec.transform(X_test)

    final_model = MultinomialNB()
    final_model.fit(X_train_vec, y_train)
    final_acc = final_model.score(X_test_vec, y_test)
    print(f"  Final Engine Test Accuracy: {final_acc*100:.2f}%")

    domain_vocab = set(word_vec.vocabulary_.keys()) - KEEP_WORDS
    response_map = df.groupby("label")["answer"].apply(list).to_dict()

    joblib.dump({
        "model": final_model,
        "vectorizer": combined_vec,
        "domain_vocab": domain_vocab,
        "response_map": response_map
    }, OUTPUT_MODEL_PATH)
    print(f"4. Saved trained engine to '{OUTPUT_MODEL_PATH}'.")

if __name__ == "__main__":
    main()
