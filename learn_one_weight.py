import numpy as np

x = np.array([1., 2., 3.])
y = np.array([2., 4., 6.])
w = 0.0
rate = 0.05

# MSE: (1/n) * sum((w*x - y)^2)
# Gradient: (2/n) * sum(x*(w*x-y))
print("Gradient descent iterations:")
for iteration in range(1, 13):
    predictions = w * x
    gradient = (2.0 / len(x)) * np.sum(x * (predictions - y))
    w = w - rate * gradient
    print(f"Iteration {iteration}: w = {w:.6f}")

print("Learned weight:", w)
