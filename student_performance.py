import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("student-mat.csv", sep=";")
print("Dataset loaded successfully")

# Convert categorical data to numerical
le = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = le.fit_transform(data[column])

# Select important features (to increase accuracy)
X = data[['G1', 'G2', 'studytime', 'failures', 'absences']]
y = data['G3']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply Random Forest (High Accuracy)
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# Train model
model.fit(X_train, y_train)
print("Model trained successfully")

# Predict on test set
y_pred = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, y_pred) * 100
print("Model Accuracy:", round(accuracy, 2), "%")

# ✅ Sample prediction (fixed)
sample_data = pd.DataFrame([[15, 16, 3, 0, 5]], columns=X.columns)  # Must use same columns as X
predicted_marks = model.predict(sample_data)

print("Predicted Final Marks:", round(predicted_marks[0], 2))
