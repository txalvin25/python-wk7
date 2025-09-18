import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Task 1: Load and Explore the Dataset
try:
    # Load Titanic dataset from seaborn
    df = sns.load_dataset('titanic')
    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean dataset (fill missing values for age with mean, drop rows with missing embark_town)
    df['age'] = df['age'].fillna(df['age'].mean())
    df = df.dropna(subset=['embark_town'])
    print("\nMissing values handled.")

except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(df.describe())

# Group by 'sex' and compute mean of 'fare'
grouped = df.groupby('sex')['fare'].mean()
print("\nMean fare per sex:")
print(grouped)

# Example pattern: Which embark_town had the highest survival rate?
survival_rate = df.groupby('embark_town')['survived'].mean()
print("\nSurvival rate per embark_town:")
print(survival_rate)
print(f"\nEmbark town with highest survival rate: {survival_rate.idxmax()}")

# Task 3: Data Visualization

sns.set(style="whitegrid")

# 1. Line chart: Average fare over passenger class
plt.figure(figsize=(8, 4))
avg_fare_by_class = df.groupby('pclass')['fare'].mean()
plt.plot(avg_fare_by_class.index, avg_fare_by_class.values, marker='o')
plt.title('Average Fare by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Average Fare')
plt.tight_layout()
plt.show()

# 2. Bar chart: Survival rate per embark_town
plt.figure(figsize=(6, 4))
sns.barplot(x=survival_rate.index, y=survival_rate.values, palette="viridis")
plt.title('Survival Rate per Embark Town')
plt.xlabel('Embark Town')
plt.ylabel('Survival Rate')
plt.tight_layout()
plt.show()

# 3. Histogram: Distribution of Age
plt.figure(figsize=(6, 4))
sns.histplot(df['age'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Age')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4. Scatter plot: Age vs. Fare colored by survival
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='age', y='fare', hue='survived', palette="deep")
plt.title('Age vs. Fare by Survival')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.legend(title='Survived')
plt.tight_layout()
plt.show()