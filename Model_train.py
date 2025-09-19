# model_train.py
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# ---------------------------
# 0) LOAD DATA
# ---------------------------
df = pd.read_csv(r"C:\Users\prach\Downloads\archive\Titanic-Dataset.csv")

# Strip any whitespace from column names (common Excel issue)
df.columns = df.columns.str.strip()

# ---------------------------
# 1) MISSING VALUE HANDLING
# ---------------------------
# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Drop rows with missing Embarked
df.dropna(subset=['Embarked'], inplace=True)

# ---------------------------
# 2) FEATURES & TARGET
# ---------------------------
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features].copy()
y = df["Survived"]

# ---------------------------
# 3) ENCODE CATEGORICAL FEATURES
# ---------------------------
label_encoders = {}
for col in ["Sex", "Embarked"]:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print("Sample of encoded features:\n", X.head())

# ---------------------------
# 4) TRAIN-TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=45
)

# ---------------------------
# 5) TRAIN DECISION TREE
# ---------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# 6) EVALUATE
# ---------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# 7) SAVE MODEL AND ENCODERS
# ---------------------------
joblib.dump(model, "model.pkl")
joblib.dump(label_encoders, "encoders.pkl")
print("Saved model -> model.pkl")
print("Saved encoders -> encoders.pkl")

# ---------------------------
# 8) SAVE DECISION TREE PLOT
# ---------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Not Survived", "Survived"],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.savefig("tree.png", bbox_inches="tight")
plt.close()
print("Saved decision tree plot -> tree.png")

# ---------------------------
# 9) EXAMPLE SINGLE-SAMPLE PREDICTION
# ---------------------------
sample_raw = {
    "Pclass": 3,
    "Sex": "male",
    "Age": 29,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
}

# Encode sample
sample = {
    k: (label_encoders[k].transform([v])[0] if k in label_encoders else v)
    for k, v in sample_raw.items()
}
sample_df = pd.DataFrame([sample], columns=features)
print("Sample DF (encoded):\n", sample_df)
print("Sample prediction:", model.predict(sample_df)[0])
