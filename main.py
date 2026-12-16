import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("All libraries installed successfully")



df = pd.read_csv("heart.csv")
print(df.head())
print("Dataset Shape:", df.shape)

print("Column Names:", df.columns.tolist())

print("Missing Values:")
print(df.isnull().sum())

# STEP 3: DATA UNDERSTANDING

# 1. Check dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# 2. Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# 3. Check data types
print("\nDataset Information:")
df.info()

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 6. Check target distribution
print("\nTarget Distribution:")
print(df["HeartDisease"].value_counts())

# Separate features and target

X = df.drop("HeartDisease", axis=1)

Y = df["HeartDisease"]

print("Input Features (X):")
print(X.head())

print("\nTarget (Y):")
print(Y.head())

# Split dataset into training and testing

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


print("Available columns in the dataset:")
print(df.columns.tolist())

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# Identify column types

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("Categorical Columns:", categorical_columns)
print("Numerical Columns:", numerical_columns)

# Preprocessing numerical and categorical data

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

# Apply preprocessing to training and testing data

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Processed Training Data:", X_train_processed.shape)
print("Processed Testing Data:", X_test_processed.shape)



model = LogisticRegression(max_iter=1000)

model.fit(X_train_processed, Y_train)

print("/nModel Trainig Completed Successfully")



# STEP 7: Make Predictions

Y_pred = model.predict(X_test_processed)

print("\nActual Values:")
print(Y_test.head(10).values)

print("\nPredicted Values:")
print(Y_pred[:10])




# STEP 8: Evaluate Model

accuracy = accuracy_score(Y_test, Y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")
