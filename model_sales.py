#Main Library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import joblib

#Train Test Split
from sklearn.model_selection import train_test_split

#Clustering
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

#Some Linear
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt
from statsmodels.tsa.arima.model import ARIMA

#evaluation
from sklearn.metrics import mean_squared_error, accuracy_score, silhouette_score, mean_absolute_error


#other
import io
import sktime



# Load Data
CDA = pd.read_csv('SalesFINAL12312016.csv',chunksize = 100000)
Df = []
for chunk in CDA:
    Df.append(chunk)

sales = pd.concat(Df)

sales["SalesDate"] = pd.to_datetime(sales["SalesDate"])

sales = sales.drop("Classification",axis=1)

def normalize_size(x):
    x = str(x).lower()

    #Ambil angka pertama (ukuran dasar)
    base_num = ''
    for c in x:
        if c.isdigit() or c == '.':
            base_num += c
        else:
            break

    try:
        base = float(base_num)
    except:
        base = 0

    #Default 1 pack
    pack = 1

    #Jika ada 'pk' atau '/'
    if "pk" in x:
        before_pk = x.split("pk")[0].split()
        try:
            pack = int(before_pk[-1])
        except:
            pack = 1
            
    elif "/" in x:
        try:
            pack = int(x.split("/")[0])
        except:
            pack = 1

    #Kalau ml
    if "ml" in x:
        size_ml = base

    #Kalau liter
    elif "l" in x:
        size_ml = base * 1000

    #Kalau oz
    elif "oz" in x:
        size_ml = base * 30

    #Kalau ga tau unitnya
    else:
        size_ml = base

    return size_ml * pack

sales["stock_size"] = sales["Size"].apply(normalize_size)
sales.head()

def to_ml_simple(x):
    x = str(x).lower()

    size = 0
    pack = 1

    if "pk" in x:
        before_pk = x.split("pk")[0].split()
        last_num = before_pk[-1]
        try:
            pack = int(last_num)
        except:
            pack = 1

    if "ml" in x:
        num = x.split("ml")[0]
        num = ''.join(c for c in num if c.isdigit())
        if num.isdigit():
            size = int(num)

    elif "l" in x:
        num = x.replace("l", "")
        num = ''.join(c for c in num if c.isdigit() or c == ".")
        try:
            size = float(num) * 1000
        except:
            size = 0

    elif "oz" in x:
        num = x.replace("oz", "")
        num = ''.join(c for c in num if c.isdigit() or c == ".")
        try:
            size = float(num) * 29.5735
        except:
            size = 0

    return size * pack

sales.loc[:, "True Size/ml"] = sales["Size"].apply(to_ml_simple)
sales.head(2)

############################################################3
TimeSales = sales[["SalesDate","SalesDollars"]]

monthsales = TimeSales.groupby('SalesDate')['SalesDollars'].sum().reset_index()
print(monthsales.head())


#Time Series Decomposition
monthsales = pd.DataFrame(monthsales) # Convert to data frame

train_len = 9 #we train the data with 9 month worth of data
train = monthsales[0 : train_len]
test = monthsales[train_len : ]

y_hat_sma = monthsales.copy()
ma_window = 3 #Then test it using the last three month
y_hat_sma['sma_forecast'] = monthsales['SalesDollars'].rolling(ma_window).mean()

y_hat_sma.loc[train_len:, 'sma_forecast'] = y_hat_sma.loc[train_len - 1, 'sma_forecast']

plt.figure(figsize=(12,4))
plt.plot(train['SalesDollars'], label='Train')
plt.plot(test['SalesDollars'], label='Test')
plt.plot(y_hat_sma['sma_forecast'], label='Simple moving average forecast')
plt.legend(loc='best')
plt.title('Simple Moving Average Method')
plt.show()

#is this how to strimlit?
joblib.dump(y_hat_sma,"SalesFINAL12312016.csv")





