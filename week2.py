import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score, classification_report

# ==========================================================
# Assignment 1 & Mini Project 2: House Price Prediction
# (Linear Regression)
# ==========================================================
# Rename your Kaggle House Prices CSV to "house_prices.csv"
house_df = pd.read_csv("house_prices.csv")

# Drop ID column if present
if "Id" in house_df.columns:
    house_df = house_df.drop(columns=["Id"])

# Separate target ('SalePrice') and numeric features
y_house = house_df["SalePrice"]
X_house = house_df.drop(columns=["SalePrice"]).select_dtypes(include=["number"])

# Fill missing values in numeric features with the median
X_house = X_house.fillna(X_house.median())

# Split into training (80%) and testing (20%) sets
Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    X_house, y_house, test_size=0.2, random_state=42
)

# Train Linear Regression model
lin_reg = LinearRegression()
lin_reg.fit(Xh_train, yh_train)

# Predict house prices
yh_pred = lin_reg.predict(Xh_test)

# Evaluate R² score
r2 = r2_score(yh_test, yh_pred)
print("--- House Price Prediction (Linear Regression) ---")
print(f"R² Score: {r2:.4f}")

comparison = pd.DataFrame({
    "Actual Price": yh_test.values[:10],
    "Predicted Price": yh_pred[:10].round(2)
})
print("\nSample Actual vs Predicted Prices (first 10):")
print(comparison)

# Plot predicted vs actual values
plt.figure(figsize=(8, 6))
plt.scatter(yh_test, yh_pred, alpha=0.6, color="steelblue", edgecolor="k")
min_val = min(yh_test.min(), yh_pred.min())
max_val = max(yh_test.max(), yh_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", linewidth=2)
plt.title("House Prices: Predicted vs Actual Values")
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.tight_layout()
plt.savefig("predicted_vs_actual.png")  # Saves the plot as an image
plt.show()

# ==========================================================
# Assignment 2: Titanic Survival Prediction
# (Logistic Regression)
# ==========================================================
# Uses 'titanic_cleaned.csv' from your previous mini project
# (If using the raw Kaggle Titanic file, change the name to match.)
titanic_df = pd.read_csv("titanic_cleaned.csv")

# Drop non-useful text/ID columns if they are still present
cols_to_drop = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in titanic_df.columns]
titanic_df = titanic_df.drop(columns=cols_to_drop)

# Encode any remaining text columns and fill missing values (safe for raw or cleaned CSV)
titanic_df = pd.get_dummies(titanic_df, drop_first=True)
titanic_df = titanic_df.fillna(titanic_df.median(numeric_only=True))

# Separate features and target ('Survived')
X_titanic = titanic_df.drop(columns=["Survived"])
y_titanic = titanic_df["Survived"]

# Split into training (80%) and testing (20%) sets
Xt_train, Xt_test, yt_train, yt_test = train_test_split(
    X_titanic, y_titanic, test_size=0.2, random_state=42
)

# Train Logistic Regression model
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(Xt_train, yt_train)

# Predict survival and evaluate
yt_pred = log_reg.predict(Xt_test)
accuracy = accuracy_score(yt_test, yt_pred)

print("\n--- Titanic Survival Prediction (Logistic Regression) ---")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(yt_test, yt_pred))

print("\nDone! Saved scatter plot to 'predicted_vs_actual.png'.")