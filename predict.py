import joblib

from src.preprocessing import preprocess_text

def predict_review(review):

    # load the pkl files
    model = joblib.load("models/random_forest.pkl")
    vector = joblib.load("models/tfidf_vectorizer.pkl")

    # preprocessing
    review = preprocess_text(review)
    # vectorization
    review_vector = vector.transform([review])
    # prediction
    prediction = model.predict(review_vector)[0]
    prob = model.predict_proba(review_vector).max()

    if prediction ==1:
        print(f"Positive")
        prediction = "Positive"
    else:
        print(f"Negative")
        prediction = "Negative"

    return prediction, prob