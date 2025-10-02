import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def predict_category(text):
    text_vec = vectorizer.transform([text])
    return model.predict(text_vec)[0]


if __name__ == "__main__":
    while True:
        user_input = input("Shkruaj mesazhin (ose 'exit' për të dalë): ")
        if user_input.lower() == "exit":
            break
        print("Ky mesazh është:", predict_category(user_input))
