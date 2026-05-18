import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load dataset and clean column headers
df = pd.read_csv("cardekho.csv")
df.columns = df.columns.str.strip().str.lower()

# Feature engineering: calculate car age and drop unneeded columns
df['car_age'] = 2026 - df['year']
df.drop(['year', 'name'], axis=1, inplace=True)

# Clean numeric columns in a loop
for col in ['mileage(km/ltr/kg)', 'engine', 'max_power']:
    df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

# Handle missing values & remove extreme price outliers
df.fillna(df.median(numeric_only=True), inplace=True)
df = df[df['selling_price'] < df['selling_price'].quantile(0.95)]

# Log transform km_driven in-place to handle skewness
df['km_driven'] = np.log(df['km_driven'] + 1)

# One-hot encode categorical features
df = pd.get_dummies(df, drop_first=True)

# Separate features (X) and log-transformed target (y)
X = df.drop('selling_price', axis=1)
y = np.log(df['selling_price'])

# Train-test split and standard scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predict and convert back from log scale
y_pred = model.predict(X_test_scaled)
y_test_actual = np.exp(y_test)
y_pred_actual = np.exp(y_pred)

# Print metrics
print("R2 Score:", r2_score(y_test_actual, y_pred_actual))
print("MAE:", mean_absolute_error(y_test_actual, y_pred_actual))
print("RMSE:", mean_squared_error(y_test_actual, y_pred_actual) ** 0.5)

# Plot actual vs predicted prices
plt.figure()
plt.scatter(y_test_actual, y_pred_actual, alpha=0.6, color='blue', label='Predictions')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Price")

# Draw perfect prediction reference line
min_val = min(y_test_actual.min(), y_pred_actual.min())
max_val = max(y_test_actual.max(), y_pred_actual.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
plt.legend()


# Function to predict the price of a single custom car
def predict_custom_car(car_dict):
    df_new = pd.DataFrame([car_dict])
    df_new['km_driven'] = np.log(df_new['km_driven'] + 1)
    df_new = pd.get_dummies(df_new).reindex(columns=X.columns, fill_value=0)
    df_new_scaled = scaler.transform(df_new)
    return np.exp(model.predict(df_new_scaled))[0]


# Example usage:
my_car = {
    'fuel': 'Diesel',
    'seller_type': 'Individual',
    'transmission': 'Manual',
    'owner': 'First Owner',
    'mileage(km/ltr/kg)': 20.0,
    'engine': 1200.0,
    'max_power': 80.0,
    'seats': 5.0,
    'car_age': 5,
    'km_driven': 60000
}

predicted_price = predict_custom_car(my_car)
print("\n--- Custom Car Prediction Demonstration ---")
print("Details of the car:")
for key, value in my_car.items():
    print(f"  {key}: {value}")
print(f"Predicted Selling Price: INR {predicted_price:,.2f}\n")

# Show the plot
plt.show()