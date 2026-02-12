# Task 1: Data Cleaning & Preprocessing
# Internship - Elevate Labs

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load Dataset
df = pd.read_csv("Titanic-Dataset.csv")

# 1️⃣ Explore Dataset
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# 2️⃣ Handle Missing Values

# Fill Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many null values)
df.drop(columns=['Cabin'], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 3️⃣ Convert Categorical Features into Numerical

# Label Encoding for Sex
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

# One-hot encoding for Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

print("\nAfter Encoding:")
print(df.head())

# 4️⃣ Standardization of Numerical Features

scaler = StandardScaler()
numerical_cols = ['Age', 'Fare']

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("\nAfter Scaling:")
print(df.head())

# 5️⃣ Visualize Outliers

plt.figure(figsize=(8,5))
sns.boxplot(x=df['Fare'])
plt.title("Boxplot of Fare")
plt.savefig("fare_boxplot.png")
plt.close()
print("Boxplot saved successfully ✅")


# Remove outliers using IQR method
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['Fare'] >= Q1 - 1.5*IQR) & (df['Fare'] <= Q3 + 1.5*IQR)]

print("\nDataset shape after removing outliers:", df.shape)

# Save Cleaned Dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nPreprocessing Completed Successfully ✅")
