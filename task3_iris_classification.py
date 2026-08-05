"""
TASK 3 - IRIS FLOWER CLASSIFICATION
CodSoft Data Science Internship
Dataset: built into scikit-learn, no download needed
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load data
iris = load_iris(as_frame=True)
df = iris.frame
df['species'] = df['target'].map(dict(enumerate(iris.target_names)))
print("Sample data:\n", df.head())

# 2. Split features/target
X = df[iris.feature_names]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 5. Feature importance
importances = pd.Series(model.feature_importances_, index=iris.feature_names).sort_values(ascending=False)
print("\nFeature Importance:\n", importances)

# 6. Save model (optional)
import joblib
joblib.dump(model, "iris_model.pkl")
print("\nModel saved as iris_model.pkl")
