import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle


df = pd.read_csv("dataset.csv", sep='\t', names=['label', 'text'], encoding="latin-1")

df = df.dropna(subset=['label', 'text'])
df = df[df['text'].str.strip() != '']
df['text'] = df['text'].str.lower().str.strip()

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)


vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


model = MultinomialNB()
model.fit(X_train_vec, y_train)


pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print(" Modeli u ruajt si model.pkl dhe vectorizer.pkl")
