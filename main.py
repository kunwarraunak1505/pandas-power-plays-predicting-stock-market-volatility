import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Generate synthetic stock price data
np.random.seed(42)
dates = pd.date_range(start='2023-01-01', periods=100)
prices = 100 + np.cumsum(np.random.randn(100))
df = pd.DataFrame({'Date': dates, 'Price': prices})

# Calculate daily returns
df['Returns'] = df['Price'].pct_change()
df.dropna(inplace=True)

# Feature Engineering: Rolling Statistics
df['Rolling_Mean'] = df['Returns'].rolling(window=7).mean()
df['Rolling_Std'] = df['Returns'].rolling(window=7).std()
df['Rolling_Volatility'] = df['Rolling_Std'] * np.sqrt(7) #Annualized Volatility


# Prepare data for prediction (Predicting next day's volatility based on current day's features)
X = df[['Rolling_Mean', 'Rolling_Std']]
y = df['Rolling_Volatility'].shift(-1) # Target variable is tomorrow's volatility
X.dropna(inplace=True)
y.dropna(inplace=True)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

#Example of accessing predictions (optional)
#print("Predictions:", y_pred)

#Note: This is a simplified example.  Real-world stock prediction requires significantly more sophisticated models and data.