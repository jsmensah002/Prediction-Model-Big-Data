#LINEAR REGRESSION.

#File named 'powerconsumption.csv' is imported using pandas:
import pandas as pd
power_data = pd.read_csv('powerconsumption.csv')
print(power_data)

#Data contains no nulls. All columns are in the right format. If some columns had nulls, the median of that column would have been calculated and then used to replace the null values:

# Linear regression (reg, short form of regression):
import sklearn.linear_model as linear_model
reg = linear_model.LinearRegression()

#Defining x and y (The goal is to predict the power consumptions in all three zones using three different factors):
x = power_data[['Temperature', 'Humidity', 'WindSpeed']].values
y = power_data[['PowerConsumption_Zone1','PowerConsumption_Zone2','PowerConsumption_Zone3']].values
reg.fit(x,y)

#Sample Question: With a temperature of 30C, humidity of 70%, and a windspeed of 5m/s, predict the power consumption in all three zones:
prediction1 = reg.predict([[31, 70, 5]])
print(prediction1)

#Saving this prediction model using joblib
import joblib
joblib.dump(reg, 'PowerConsumptionPrediction')

#Loading the prediction model using joblib
ppmodel = joblib.load('PowerConsumptionPrediction')

#Using the prediction model 
#E.g predict the power consumption in all three zones if the temperature is 50C, humidity is 55%, and a windspeed is 10m/s
prediction2 = ppmodel.predict([[50,55,10]])
print(prediction2)

##If your prediction is based on multiple criteria or you want the power consumption in only one zone, adjdust the x and y variables accordingly. 