import pandas as pd
import matplotlib.pyplot as pit

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression



dataset = pd.read_csv('Walmart_Vendas.csv')

dataset[['Vendas_Diarias']] = dataset[['Vendas_Semanais']].apply(lambda v: v/7)

x = dataset [['Vendas_Diarias']]
dataset [['Temperatura_Celsius']] = dataset[['Temperatura']].apply(lambda f: (f-32)* 5/9)
y = dataset ['Temperatura_Celsius']
x_treino , x_teste , y_treino , y_teste = train_test_split(x, y, test_size=1/3, random_state=0)

regressor = LinearRegression()
regressor.fit(x_treino,y_treino)
y_pred = regressor.predict(x_teste)

pit.figure(figsize=(15,8))
pit.plot(x,y, 'Dr')
pit.title('Teste de Regrassão Linear de Vendas Diarias x Temperatura em Celsius')
pit.xlabel('Vendas Diarias')
pit.ylabel('Temperatura em Celsius')
pit.show()



pit.figure(figsize=(15,8))
pit.plot(x_teste,y_teste, 'Dr')
pit.plot(x_treino, regressor.predict(x_treino), color='blue')
pit.title('Regressão Linear de Vendas Diarias x Temperatura em Celsius')
pit.xlabel('Vendas Diarias')
pit.ylabel('Temperatura em Celsius')
pit.show()