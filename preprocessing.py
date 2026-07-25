import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load Dataset
df = pd.read_csv("data/car_insurance_fraud_dataset.csv")

# Handle Missing Values
df["authorities_contacted"] = df["authorities_contacted"].fillna("None")

# Drop Unnecessary Columns
df = df.drop(["policy_id", "incident_date"], axis=1)

# Encode Target Column
df["fraud_reported"] = df["fraud_reported"].map({"Y": 1, "N": 0})

# Store Label Encoders
label_encoders = {}

# Encode Categorical Columns
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))
    label_encoders[column] = encoder

# Save Label Encoders
joblib.dump(label_encoders, "label_encoders.pkl")

# Features and Target
X = df.drop("fraud_reported", axis=1)
y = df["fraud_reported"]

print("Preprocessing Completed Successfully!")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
print("Feature Columns:")
print(list(X.columns))
print(df["fraud_reported"].value_counts())