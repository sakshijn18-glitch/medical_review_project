# loading Libaries
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from src.preprocessing import preprocess_text
from src.feature_engineering import create_tfidf, transform_text,save_vectorizer,load_vectorizer
from src.model_training import train_model,evaluate_model,save_model,load_model

# Dataset
DATA_PATH = "data/medicine_reviews.csv"

MODEL_Folder="models"
os.makedirs(MODEL_Folder,exist_ok=True)

print("Loading data...")
df = pd.read_csv(r"data/medicine_reviews.csv")

# Independent Column
TEXT_COLUMN="review"

# Dependent Column
TARGET_COLUMN="label"

# Dropping missing rows
df.dropna(inplace=True)

# test with one row
# text = df[TEXT_COLUMN][0]
# result = preprocess_text(text)
# print(f"The Actual text is {text} \n and preprocced text is. {result}")

df[TEXT_COLUMN] = df[TEXT_COLUMN].apply(preprocess_text)

df[TARGET_COLUMN] = df[TARGET_COLUMN].map({'positive':1,'negative':0})

X_train, X_test, y_train, y_test = train_test_split( df[TEXT_COLUMN], df[TARGET_COLUMN],test_size=0.2, random_state=42)

print("Creating the TF-IDF")

vectorizer,X_train_tfidf = create_tfidf(X_train)

X_test_tfidf = transform_text(vectorizer,X_test)

print("Training the Model")

model = train_model(X_train_tfidf, y_train)

evaluate_model(model, X_test_tfidf, y_test)


print("Saving the Model and Vectorizer")

save_vectorizer(vectorizer,"models/tfidf_vectorizer.pkl")

save_model(model,"models/random_forest.pkl")

print("Training Completed!....")