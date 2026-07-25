import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/car_insurance_fraud_dataset.csv")

# ==========================================
# BASIC DATA EXPLORATION
# ==========================================

print("Dataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

df["authorities_contacted"] = df["authorities_contacted"].fillna("None")

# ==========================================
# GRAPH 1: FRAUD DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))
sns.countplot(x="fraud_reported", data=df)
plt.title("Fraud Distribution")
plt.show()

# ==========================================
# GRAPH 2: INCIDENT TYPE VS FRAUD
# ==========================================

plt.figure(figsize=(10,5))
sns.countplot(x="incident_type", hue="fraud_reported", data=df)
plt.title("Incident Type vs Fraud")
plt.xticks(rotation=20)
plt.show()

# ==========================================
# GRAPH 3: POLICE REPORT VS FRAUD
# ==========================================

plt.figure(figsize=(8,5))
sns.countplot(x="police_report_available", hue="fraud_reported", data=df)
plt.title("Police Report Availability vs Fraud")
plt.show()

# ==========================================
# GRAPH 4: CLAIM AMOUNT DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df["claim_amount"], bins=30, kde=True)
plt.title("Distribution of Claim Amount")
plt.show()

# ==========================================
# GRAPH 5: CLAIM AMOUNT VS FRAUD
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x="fraud_reported", y="claim_amount", data=df)
plt.title("Claim Amount vs Fraud")
plt.show()

# ==========================================
# GRAPH 6: INCIDENT SEVERITY VS FRAUD
# ==========================================

plt.figure(figsize=(8,5))
sns.countplot(x="incident_severity", hue="fraud_reported", data=df)
plt.title("Incident Severity vs Fraud")
plt.show()

# ==========================================
# GRAPH 7: TOTAL CLAIM AMOUNT VS FRAUD
# ==========================================

plt.figure(figsize=(8,5))
sns.boxplot(x="fraud_reported", y="total_claim_amount", data=df)
plt.title("Total Claim Amount vs Fraud")
plt.show()