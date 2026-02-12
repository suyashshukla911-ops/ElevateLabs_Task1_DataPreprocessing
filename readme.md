# Task 1: Data Cleaning & Preprocessing

## Objective
To clean and preprocess raw Titanic dataset for Machine Learning.

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Steps Performed

1. Imported dataset and explored data (null values, datatypes).
2. Handled missing values:
   - Filled Age using median
   - Filled Embarked using mode
   - Dropped Cabin column
3. Converted categorical variables:
   - Label Encoding (Sex)
   - One-hot Encoding (Embarked)
4. Standardized numerical features (Age, Fare).
5. Detected and removed outliers using IQR method.
6. Saved cleaned dataset.

## Output
Cleaned dataset saved as:
cleaned_titanic.csv
