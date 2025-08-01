import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# Load dataset
data = pd.read_csv("D:\\Datasets\\vehicle_data.csv")

# Drop rows with missing target values (price)
data = data.dropna(subset=["price"])

# Drop the 'description' column if present
if 'description' in data.columns:
    data = data.drop("description", axis=1)

# Drop rows with any missing values in features
data = data.dropna()

# Separate features and target
X = data.drop("price", axis=1)
Y = data["price"]

# Convert categorical columns to numeric using LabelEncoder
label_encoders = {}
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le  # Save encoders for later use if needed

# Convert target to NumPy array
Y = Y.values

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Train Random Forest
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, Y_train)
rf_pred = rf_model.predict(X_test)

# Train Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, Y_train)
lr_pred = lr_model.predict(X_test)

# Train Decision Tree
dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, Y_train)
dt_pred = dt_model.predict(X_test)

# Evaluation function
def evaluate_model(name, y_true, y_pred):
    print(f"--- {name} ---")
    print("Mean Squared Error (MSE):", mean_squared_error(y_true, y_pred))
    print("R-squared (R²):", r2_score(y_true, y_pred))
    print()

# Evaluate models
evaluate_model("Random Forest Regressor", Y_test, rf_pred)
evaluate_model("Linear Regression", Y_test, lr_pred)
evaluate_model("Decision Tree Regressor", Y_test, dt_pred)

# Save the Random Forest model
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
