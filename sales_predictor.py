import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
# Load dataset
df = pd.read_csv("retail_sales_dataset.csv")
# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"])
# Aggregate weekly sales
weekly_sales = (
    df
    .set_index("Date")
    .resample("W")["Total Amount"]
    .sum()
    .reset_index()
)

# Create LAG Features
for lag in [1,2,3,4,8,12]:
    weekly_sales[f"lag_{lag}"] = weekly_sales["Total Amount"].shift(lag)

# Calender features (improves accuracy)
weekly_sales["month"] = weekly_sales["Date"].dt.month

# Remove rows with missing values
weekly_sales.dropna(inplace=True)

# Split features
feature_cols = [col for col in weekly_sales.columns if
col.startswith("lag_")]
feature_cols.append("month")

X = weekly_sales[feature_cols]
y = weekly_sales["Total Amount"]

# Time aware train test split
split_index = int(len(weekly_sales) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train Model
model = GradientBoostingRegressor(
    n_estimators=800,
    learning_rate=0.02,
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=3,
    subsample=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
mean_sales = weekly_sales["Total Amount"].mean()
relative_mae = (mae / mean_sales) * 100

print("\n====MODEL PERFORMANCE====")
print(f"Weekly MAE: {mae:.2f}")
print(f"Average Weekly Sales: {mean_sales:.2f}")
print(f"Relative MAE: {relative_mae:.2f}%")


# Visualize actual vs predicted
plt.figure(figsize=(10, 5))
plt.plot(y_test.values, label="Actual Sales")
plt.plot(predictions, label="Predicted Sales")
plt.legend()
plt.title("Actual vs Predicted Weekly Sales")
plt.show()

# User Input Prediction Function
def predict_next_week_sales(lags, month):
    data = lags + [month]
    return model.predict([data])[0]

# Predict next Week sales
last_row = weekly_sales.iloc[-1]

auto_prediction = predict_next_week_sales(
    lags=[
        last_row["lag_1"],
        last_row["lag_2"],
        last_row["lag_3"],
        last_row["lag_4"],
        last_row["lag_8"],
        last_row["lag_12"],
    ],
    month=last_row["month"]
)

print("\n ==== ENTER DATA TO PREDICT NEXT WEEK SALES ====")
lag_1 = float(input("Sales 1 week ago: "))
lag_2 = float(input("Sales 2 weeks ago: "))
lag_3 = float(input("Sales 3 weeks ago: "))
lag_4 = float(input("Sales 4 weeks ago: "))
lag_8 = float(input("Sales 8 weeks ago: "))
lag_12 = float(input("Sales 12 weeks ago: "))
month = int(input("Enter month (1-12): "))

user_prediction = predict_next_week_sales(
    lags=[lag_1, lag_2, lag_3, lag_4, lag_8, lag_12],
    month=month
)

print(f"\nPredicted Next Week sales: {user_prediction:.2f}")