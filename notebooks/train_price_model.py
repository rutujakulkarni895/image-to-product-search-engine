import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.sparse import hstack

print("Loading ML dataset...")

# Load dataset
df = pd.read_csv("electronics_products_price_valid.csv")

print("Dataset size:", len(df))

# ---------------------------
# Features
# ---------------------------

text_feature = df["title"]

numeric_features = df[[
    "average_rating",
    "rating_number"
]].fillna(0)

target = df["price"]

# ---------------------------
# TF-IDF for title
# ---------------------------

print("Vectorizing product titles...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

title_vectors = vectorizer.fit_transform(text_feature)

# ---------------------------
# Combine text + numeric
# ---------------------------

X = hstack([title_vectors, numeric_features])

y = target

# ---------------------------
# Train/Test split
# ---------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ---------------------------
# Train Model
# ---------------------------

print("Training Random Forest model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---------------------------
# Predictions
# ---------------------------

y_pred = model.predict(X_test)

# ---------------------------
# Evaluation
# ---------------------------

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-----------------------")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# ---------------------------
# Show sample predictions
# ---------------------------

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions:")
print(results.head())