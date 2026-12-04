"""04 - Sigmoid, ReLU ve tanh aktivasyon fonksiyonları."""
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("Girdiler:", x)
print("Sigmoid:", np.round(sigmoid(x), 3))
print("ReLU:", relu(x))
print("Tanh:", np.round(np.tanh(x), 3))
# Sigmoid: (0,1), tanh: (-1,1), ReLU: negatifte 0, pozitifte x.
