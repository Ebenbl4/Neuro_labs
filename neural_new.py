import numpy as np

class Perceptron:
    def __init__(self, inputSize, hiddenSizes, outputSize):
        self.weights = []
        layer_sizes = [inputSize] + hiddenSizes + [outputSize]
        for i in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[i]
            out_dim = layer_sizes[i+1]
            W = np.zeros((1 + in_dim, out_dim))
            if i < len(layer_sizes) - 2:
                W[0, :] = np.random.randint(0, 3, size=(out_dim))
                W[1:, :] = np.random.randint(-1, 2, size=(in_dim, out_dim))
            else:
                W = np.random.randint(0, 2, size=(1 + in_dim, out_dim)).astype(np.float64)
            
            self.weights.append(W)
        
    def predict(self, Xp):
        current_signal = Xp
        for W in self.weights[:-1]:
            net_input = np.dot(current_signal, W[1:, :]) + W[0, :]
            current_signal = np.where(net_input >= 0.0, 1, -1).astype(np.float64)
        
        last_hidden_output = current_signal
        W_last = self.weights[-1]
        out_net = np.dot(last_hidden_output, W_last[1:, :]) + W_last[0, :]
        out = np.where(out_net >= 0.0, 1, -1).astype(np.float64)
        return out, last_hidden_output

    def train(self, X, y, n_iter=5, eta=0.01):
        for i in range(n_iter):
            for xi, target, j in zip(X, y, range(X.shape[0])):
                pr, hidden = self.predict(xi)
                self.weights[-1][1:] += ((eta * (target - pr)) * hidden).reshape(-1, 1)
                self.weights[-1][0] += eta * (target - pr)
        return self