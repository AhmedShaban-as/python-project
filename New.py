import numpy as np

# Fix seed for reproducibility (optional)
np.random.seed(42)

# Sample input
x = np.array([0.6, -0.3])   # example input (x1, x2)

# Random weights in range [-0.5, 0.5]
W1 = np.random.uniform(-0.5, 0.5, (2, 2))   # input -> hidden
W2 = np.random.uniform(-0.5, 0.5, (1, 2))   # hidden -> output

# Biases
b1 = 0.5
b2 = 0.7

# Tanh activation
def tanh(x):
    return np.tanh(x)

# Forward propagation

# Hidden layer
z1 = np.dot(W1, x) + b1
a1 = tanh(z1)

# Output layer
z2 = np.dot(W2, a1) + b2
output = tanh(z2)

# Print results
print("Weights W1:\n", W1)
print("Weights W2:\n", W2)
print("Hidden layer output:\n", a1)
print("Final network output:\n", output)