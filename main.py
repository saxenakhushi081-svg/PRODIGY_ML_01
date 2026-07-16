# Import libraries
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load the dataset
df = pd.read_csv("data/train.csv")

# Display the first 5 rows
print("\nFirst 5 Rows of Dataset")
print(df.head())
# Shape of the dataset
print("Shape of dataset:", df.shape)

# Column names
print("\nColumns:")
print(df.columns)

# Basic information
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Select input features
X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath']]

# Select target variable
y = df['SalePrice']

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# Create the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# Predict house prices using the test data
y_pred = model.predict(X_test)

print("\nPredicted House Prices:")
print(y_pred[:5])

print("\nActual House Prices:")
print(y_test.head())


# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)


# Plot Actual vs Predicted Prices
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color='blue')

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linewidth=2
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")

plt.show()
# Plot Actual vs Predicted Prices
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color='blue')

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linewidth=2
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")

# Save the graph
plt.savefig("images/actual_vs_predicted.png", dpi=300)

# Display the graph
plt.show()

joblib.dump(model, "house_price_model.pkl")

print("\nModel saved successfully!")

#EXAMPLE USAGE OF THE MODEL
# Predict price for a custom house
square_feet = 2000
bedrooms = 3
bathrooms = 2

custom_house = [[square_feet, bedrooms, bathrooms]]

predicted_price = model.predict(custom_house)

print("\nCustom House Prediction")
print(f"Square Feet : {square_feet}")
print(f"Bedrooms    : {bedrooms}")
print(f"Bathrooms   : {bathrooms}")
print(f"Predicted Price : ${predicted_price[0]:,.2f}")