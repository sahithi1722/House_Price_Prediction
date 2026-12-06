
# House Price Prediction using Linear Regression

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load dataset
data = pd.read_csv("train.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# 3. Select required features
data["TotalBathrooms"] = (
    data["FullBath"]
    + 0.5 * data["HalfBath"]
    + data["BsmtFullBath"]
    + 0.5 * data["BsmtHalfBath"]
)

X = data[["GrLivArea", "BedroomAbvGr", "TotalBathrooms"]]
y = data["SalePrice"]

# 4. Handle missing values
X = X.fillna(X.median())

# 5. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# 6. Create Linear Regression model
model = LinearRegression()

# 7. Train the model
model.fit(X_train, y_train)

print("Model Training Completed!")

# 8. Predict house prices
y_pred = model.predict(X_test)

# 9. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("R2 Accuracy:", round(r2 * 100, 2), "%")

# 10. Compare actual and predicted prices
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices:")
print(results.head(10))

# 11. Visualize predictions
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("prediction_graph.png")
plt.show()

# 12. Predict price for a new house
new_house = pd.DataFrame({
    "GrLivArea": [2000],
    "BedroomAbvGr": [3],
    "TotalBathrooms": [2]
})

predicted_price = model.predict(new_house)

print("\nNew House Details:")
print("Square Footage: 2000")
print("Bedrooms: 3")
print("Bathrooms: 2")
print("Predicted House Price: $", round(predicted_price[0], 2))
