import pandas as pd
import numpy as np
df = pd.read_csv('iris.csv')
#print("Первые 5 строк:\n", df.head())
X = df.iloc[:, [0, 1, 2]].values
y_raw = df.iloc[:, 4].values
unique = np.unique(y_raw)
class_to_int = {name: i for i, name in enumerate(unique)}
y = np.array([class_to_int[name] for name in y_raw])
np.random.seed(42)
W = np.random.random((3, 4))
eta = 0.01
epochs = 150
n_samples = len(y)
for epoch in range(epochs):
    indices = np.random.permutation(n_samples)
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    errors_in_epoch = 0
    for xi, true_class in zip(X_shuffled, y_shuffled):
        for class_j in range(3):
            target = 1 if true_class == class_j else -1
            activation = W[class_j][0] + np.dot(W[class_j][1:], xi)
            predict = 1 if activation >= 0 else -1
            error = target - predict
            if error != 0:
                W[class_j][1:] += eta * error * xi
                W[class_j][0]  += eta * error
                errors_in_epoch += 1
    if (epoch + 1) % 20 == 0:
        print(f"Эпоха {epoch+1}: количество обновлений = {errors_in_epoch}")
def predict_class(x):
    scores = [W[j][0] + np.dot(W[j][1:], x) for j in range(3)]
    return np.argmax(scores)
predictions = [predict_class(x) for x in X]
errors = sum(p != t for p, t in zip(predictions, y))
accuracy = 1 - errors / n_samples
print(f"\nОшибок на обучающей выборке: {errors} из {n_samples}")
print(f"Точность: {accuracy:.2%}")
