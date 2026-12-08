import numpy as np

# NumPy array and basic statistics
arr = np.array([2, 4, 6])
print("NumPy array:", arr)
print("Mean:", np.mean(arr))
print("Population variance:", np.var(arr, ddof=0))

# Dot product
a = np.array([2, 3])
b = np.array([4, 5])
print("Dot product:", np.dot(a, b))

# Correlation
x = np.array([1, 2, 3])
y = x * 2
print("Correlation of x and 2x:", np.corrcoef(x, y)[0, 1])

# Gradient descent for f(w) = (w - 1)^2
# Gradient: f'(w) = 2(w - 1)
w = 3.0
learning_rate = 0.1
print("\nGradient descent (learning rate 0.1):")
for step in range(1, 6):
    gradient = 2 * (w - 1)
    w = w - learning_rate * gradient
    print(f"Step {step}: w = {w:.6f}")

# Demonstrate instability with learning rate 1.1
w = 3.0
learning_rate = 1.1
print("\nGradient descent instability (learning rate 1.1):")
for step in range(1, 6):
    gradient = 2 * (w - 1)
    w = w - learning_rate * gradient
    print(f"Step {step}: w = {w:.6f}")
