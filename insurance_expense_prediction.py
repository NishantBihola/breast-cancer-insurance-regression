# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV

# Step 2: Load the dataset
data = pd.read_csv('insurance.csv')

# Step 3: Check and drop missing values
data.dropna(inplace=True)

# Step 4: Preprocessing (Encode categorical features, scale the data)
data = pd.get_dummies(data, drop_first=True)  # Encoding categorical columns
scaler = StandardScaler()
data_scaled = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

# Step 5: Visualizations (Pairplot, Correlation Matrix, Box Plots)
sns.pairplot(data)
plt.show()
sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.show()
sns.boxplot(data=data)
plt.show()

# Step 6: Data splitting (80% train, 10% validation, 10% test)
X = data.drop('charges', axis=1)
y = data['charges']
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Step 7: Train models (Decision Tree, Random Forest, SVR)
models = {
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "SVR": SVR()
}

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    print(f"{model_name} - R2: {r2_score(y_val, y_pred):.2f}, MSE: {mean_squared_error(y_val, y_pred):.2f}, MAE: {mean_absolute_error(y_val, y_pred):.2f}")

# Step 8: Cross-validation (for Random Forest)
rf = RandomForestRegressor(random_state=42)
rf_cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2')
print(f"Random Forest Cross-validated R2: {rf_cv_scores.mean():.2f}")

# Step 9: Model tuning with GridSearchCV (Optional for better performance)
param_grid = {
    'Random Forest': {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10]
    },
    'Decision Tree': {
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
}

# Hyperparameter tuning for Random Forest
grid_search_rf = GridSearchCV(estimator=rf, param_grid=param_grid['Random Forest'], cv=5, scoring='r2')
grid_search_rf.fit(X_train, y_train)
print(f"Best Random Forest Params: {grid_search_rf.best_params_}")

# Hyperparameter tuning for Decision Tree
grid_search_dt = GridSearchCV(estimator=DecisionTreeRegressor(random_state=42), param_grid=param_grid['Decision Tree'], cv=5, scoring='r2')
grid_search_dt.fit(X_train, y_train)
print(f"Best Decision Tree Params: {grid_search_dt.best_params_}")

# Step 10: Final Model Evaluation (with best params)
rf_best = grid_search_rf.best_estimator_
rf_best.fit(X_train, y_train)
y_pred_rf_best = rf_best.predict(X_val)
print(f"Tuned Random Forest R2: {r2_score(y_val, y_pred_rf_best):.2f}")

dt_best = grid_search_dt.best_estimator_
dt_best.fit(X_train, y_train)
y_pred_dt_best = dt_best.predict(X_val)
print(f"Tuned Decision Tree R2: {r2_score(y_val, y_pred_dt_best):.2f}")
