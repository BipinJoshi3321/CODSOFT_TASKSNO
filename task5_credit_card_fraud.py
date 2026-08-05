"""
TASK 5 - CREDIT CARD FRAUD DETECTION
CodSoft Data Science Internship

IMPORTANT: This dataset is ~150MB and requires a free Kaggle account.
Download it here (2 min):
  1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  2. Click "Download" (login with Google is fastest)
  3. Unzip and place "creditcard.csv" in the SAME folder as this script
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE  # pip install imbalanced-learn

# 1. Load data
df = pd.read_csv("creditcard.csv")
print("Shape:", df.shape)
print(df['Class'].value_counts())  # 0 = genuine, 1 = fraud (highly imbalanced)

# 2. Scale 'Amount' and 'Time' (rest are already PCA-scaled V1-V28)
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])
df['Time'] = scaler.fit_transform(df[['Time']])

# 3. Features / target
X = df.drop(columns=['Class'])
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Handle class imbalance with SMOTE (oversample minority/fraud class)
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("\nAfter SMOTE:", y_train_res.value_counts())

# 5. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_res, y_train_res)

# 6. Evaluate
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nROC-AUC Score:", roc_auc_score(y_test, y_pred))

# 7. Save model
import joblib
joblib.dump(model, "fraud_model.pkl")
print("\nModel saved as fraud_model.pkl")
