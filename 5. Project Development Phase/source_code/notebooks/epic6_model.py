# ============================================================
# EPIC 6: Fitting the Model & Predicting Results
# ============================================================

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---- Story 1: Fit the Model ----
reg = LinearRegression()
reg.fit(x_train, y_train)

# ---- Story 2: Test with few values ----
#testing with few values
y_pred = reg.predict([[13,72.0,5.2,3341.0,14.4]])
print(y_pred)
# Output: [[0.59410218]]

# ---- Story 2: Predict on test set ----
#predicting and printing the result
y_pred = reg.predict(x_test)
print(y_pred)

# ---- y_test Values ----
#y_test Values
y_test

# ---- R-Squared Score ----
r2_score(y_test, y_pred)

# ---- Actual vs Predicted Scatter Plot ----
plt.scatter(y_test, y_pred, color='steelblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual HDI")
plt.ylabel("Predicted HDI")
plt.title("Actual vs Predicted HDI Score")
plt.show()
