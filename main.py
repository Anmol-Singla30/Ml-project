import pandas as pd

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

# Inspect data
print(df.head())
print(df.info())
print(df.describe())

# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing)
df.drop(columns=['Cabin'], inplace=True)

# Encode categorical
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

import matplotlib.pyplot as plt
import seaborn as sns

# Survival count
sns.countplot(x='Survived', data=df)
plt.show()

# Correlation
sns.heatmap(df.corr(), annot=True)
plt.show()
# Create Family Size feature
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Drop unnecessary columns
df.drop(columns=['Name', 'Ticket', 'PassengerId'], inplace=True)