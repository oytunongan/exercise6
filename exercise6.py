import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv("Boston_housing.csv")
X = df[df.columns[0:11]]
X_norm = preprocessing.normalize(X, axis=0)
y = df['medv'].values

X_train, X_val, y_train, y_val = train_test_split(X_norm, y, train_size=0.7, random_state=31)

lreg = LinearRegression()
lreg.fit(X_train, y_train)
y_val_pred = lreg.predict(X_val)
mse = mean_squared_error(y_val, y_val_pred)
print ("Multi-linear regression validation MSE is", mse)
lreg_coef = dict(zip(X.columns, np.transpose(lreg.coef_)))
lreg_x = list(lreg_coef.keys())
lreg_y = list(lreg_coef.values())

lasso_reg = Lasso(alpha=0.008)
lasso_reg.fit(X_train, y_train)
y_val_pred =lasso_reg.predict(X_val)
mse_lasso = mean_squared_error(y_val, y_val_pred)
print ("Lasso validation MSE is", mse_lasso)
lasso_coef = dict(zip(X.columns, np.transpose(lasso_reg.coef_))) 
lasso_x = list(lasso_coef.keys())
lasso_y = list(lasso_coef.values())

ridgeReg = Ridge(alpha=0.008)
ridgeReg.fit(X_train, y_train)
y_val_pred = ridgeReg.predict(X_val)
mse_ridge = mean_squared_error(y_val, y_val_pred)
print ("Ridge validation MSE is", mse_ridge)
ridge_coef = dict(zip(X.columns, np.transpose(ridgeReg.coef_)))
ridge_x = list(ridge_coef.keys())
ridge_y = list(ridge_coef.values())

plt.rcdefaults()
plt.barh(lreg_x,lreg_y,1.0, align='edge',color="#D3B4B4", label="Linear Regression")
plt.barh(lasso_x,lasso_y,0.75 ,align='edge',color="#81BDB2",label = "Lasso regularisation")
plt.barh(ridge_x,ridge_y,0.25 ,align='edge',color="#7E7EC0", label="Ridge regularisation")
plt.grid(linewidth=0.2)
plt.xlabel("Coefficient")
plt.ylabel("Predictors")
plt.legend(loc='best')
plt.show()

