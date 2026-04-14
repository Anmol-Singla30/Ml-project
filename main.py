import pandas as pd

# Load dataset
df = pd.read_csv('Titanic-Dataset.csv')

# Inspect data
print("Loading Dataset...")
df = pd.read_csv("data/titanic.csv")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# Convert categorical to numerical
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

print("\nAfter Preprocessing:")
print(df.info())


print("\nPerforming EDA...")

# Survival count
plt.figure()
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")


print("\nFeature Engineering...")

# Create Family Size feature
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Drop unnecessary columns
df.drop(columns=['Name', 'Ticket', 'PassengerId'], inplace=True)

print("\nColumns after Feature Engineering:")
print(df.columns)

print("\nTraining Model...")

X = df.drop('Survived', axis=1)
y = df['Survived']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model Training Completed!")


# # Survival count
# sns.countplot(x='Survived', data=df)
# plt.show()

# # Correlation
# sns.heatmap(df.corr(), annot=True)
# plt.show()
# # Create Family Size feature
# df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# # Drop unnecessary columns
# df.drop(columns=['Name', 'Ticket', 'PassengerId'], inplace=True)
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression

# X = df.drop('Survived', axis=1)
# y = df['Survived']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model = LogisticRegression(max_iter=1000)
# model.fit(X_train, y_train)

# from sklearn.metrics import accuracy_score, classification_report

# y_pred = model.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))