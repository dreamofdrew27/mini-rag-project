import os
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_texts(folder):
    texts = []
    filenames = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        with open(path, "r", encoding="utf-8") as f:
            texts.append(f.read())
            filenames.append(file)

    return filenames, texts

filenames, texts = load_texts("data")

df = pd.DataFrame({
    "file": filenames,
    "text": texts
})

print(df)

df["length"] = df["text"].apply(len)
df["word_count"] = df["text"].apply(lambda x: len(x.split()))

print(df[["file", "word_count"]])

avg_words = np.mean(df["word_count"])
print("Average words:", avg_words)

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(df["text"])

def search(query, top_k=2):
    query_vec = vectorizer.transform([query])

    similarities = cosine_similarity(query_vec, vectors).flatten()

    top_indices = similarities.argsort()[-top_k:][::-1]

    return df.iloc[top_indices]

while True:
    query = input("\nAsk something: ")

    results = search(query)

    print("\nTop matches:")
    for _, row in results.iterrows():
        print("-", row["file"])
