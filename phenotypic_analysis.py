import pandas as pd
import matplotlib.pyplot as plt

# Load phenotypic CSV file
df = pd.read_csv("Phenotypic_V1_0b_preprocessed1.csv")

# Basic info
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Count ASD vs Control
print("\nASD vs Control counts:")
print(df['DX_GROUP'].value_counts())

# Age statistics
print("\nAge stats:")
print(df['AGE_AT_SCAN'].describe())

# Plot age distribution by group
df['AGE_AT_SCAN'].hist(by=df['DX_GROUP'], bins=20)
plt.suptitle("Age Distribution: ASD vs Control")
plt.show()

# Plot subjects per collection site
df['SITE_ID'].value_counts().plot(kind='bar', figsize=(10, 5))
plt.title("Subjects per Collection Site")
plt.ylabel("Count")
plt.show()
