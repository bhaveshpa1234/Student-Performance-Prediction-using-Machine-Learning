import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv('Student.csv')

X = data[['Hours']]
y = data['Score']

model = LinearRegression()
model.fit(X,y)

predicted_scores = model.predict(X)

mae = mean_absolute_error(y, predicted_scores)
print("Mean Absolute Error:", mae)
mse = mean_squared_error(y, predicted_scores)
print("Mean Squared Error:", mse)
rmse = np.sqrt(mse)
print("Root Mean Squared Error:", rmse)

new_prediction = float(input("Enter hours studied: "))
predicted_score = model.predict(pd.DataFrame([[new_prediction]], columns=['Hours']))

print("Predicted Score:", predicted_score[0])

# plt.figure(figsize=(8,5))

# plt.scatter(X, y, color='blue')
# plt.plot(X, model.predict(X), color='red')

# plt.title('Best Fit Line')
# plt.xlabel('Hours')
# plt.ylabel('Score')
# plt.grid(True)

# plt.show()

plt.figure(figsize=(8,5))

residuals = y - predicted_scores

plt.hist(residuals, bins=5, color='purple', edgecolor='black')
plt.title('Residual Distribution')
plt.xlabel('Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.grid(True)

plt.show()