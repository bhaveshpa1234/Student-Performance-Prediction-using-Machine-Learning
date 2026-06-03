import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv('Student_Performance.csv')

X = data[['study_hours']]
y = data['overall_score']

model = LinearRegression()
model.fit(X, y)

predicted_scores = model.predict(X)

mae = mean_absolute_error(y, predicted_scores)
print("Mean Absolute Error:", round(mae, 2))
mse = mean_squared_error(y, predicted_scores)
print("Mean Squared Error:", round(mse, 2))
rmse = np.sqrt(mse)
print("Root Mean Squared Error:", round(rmse, 2))
r2 = r2_score(y, predicted_scores)
print("R-squared:", round(r2, 2))   # Closer to 1 indicates a better fit

#histogram of residuals
plt.figure(figsize=(10, 6))
plt.hist(y - predicted_scores, bins=20, edgecolor='k')
plt.title('Histogram of Residuals')
plt.xlabel('Final Score - Predicted Score')
plt.ylabel('Number of students')
plt.grid(True)
plt.show()
