import numpy as np

class Perceptron:
    def __init__(self, input_size, lr=0.1, epochs=100):
        self.weights = np.zeros(input_size + 1)  # +1 for bias
        self.lr = lr
        self.epochs = epochs

    def activation_fn(self, x):
        return 1 if x >= 0 else 0

    def predict(self, x):
        z = np.dot(x, self.weights[1:]) + self.weights[0]
        return self.activation_fn(z)

    def train(self, X, y):
        history = []
        for epoch in range(self.epochs):
            total_error = 0
            for inputs, label in zip(X, y):
                prediction = self.predict(inputs)
                error = label - prediction
                total_error += abs(error)
                self.weights[1:] += self.lr * error * inputs
                self.weights[0] += self.lr * error
            
            history.append({
                'epoch': epoch,
                'weights': self.weights.copy(),
                'error': total_error
            })
            if total_error == 0:
                break
        return history

def get_logic_gate_data(gate_type="AND"):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    if gate_type == "AND":
        y = np.array([0, 0, 0, 1])
    elif gate_type == "OR":
        y = np.array([0, 1, 1, 1])
    elif gate_type == "NAND":
        y = np.array([1, 1, 1, 0])
    elif gate_type == "NOR":
        y = np.array([1, 0, 0, 0])
    return X, y
