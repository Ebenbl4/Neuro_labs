import pandas as pd
import numpy as np
from neural_new import Perceptron

df = pd.read_csv('data.csv')
df = df.iloc[np.random.permutation(len(df))]
y = df.iloc[0:100, 4].values 
y = np.where(y == "Iris-setosa", 1, -1)
X = df.iloc[0:100, [0, 2]].values
inputSize = X.shape[1] 

hiddenSizes = [6, 4] 

outputSize = 1 
NN = Perceptron(inputSize, hiddenSizes, outputSize)
NN.train(X, y, n_iter=150, eta = 0.01)

y = df.iloc[:, 4].values
y = np.where(y == "Iris-setosa", 1, -1)
X = df.iloc[:, [0, 2]].values
out, hidden_predict = NN.predict(X)

error_sum = sum(out - y.reshape(-1, 1))
print(f"Sum of errors: {error_sum}")