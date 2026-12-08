import numpy as np

hours = np.array([1, 2, 3, 4, 5])
scores = np.array([40, 52, 63, 72, 88])

print("Mean hours:", np.mean(hours))
print("Median hours:", np.median(hours))
print("Population variance of hours:", np.var(hours, ddof=0))
print("Sample variance of hours:", np.var(hours, ddof=1))
print("Population covariance:", np.cov(hours, scores, ddof=0)[0, 1])
print("Sample covariance:", np.cov(hours, scores, ddof=1)[0, 1])
print("Pearson correlation:", np.corrcoef(hours, scores)[0, 1])

# Replace the last hour value with 25 and compare mean and median
modified_hours = hours.copy()
modified_hours[-1] = 25
print("\nOutlier experiment:")
print("Modified hours:", modified_hours)
print("Original mean:", np.mean(hours))
print("Modified mean:", np.mean(modified_hours))
print("Original median:", np.median(hours))
print("Modified median:", np.median(modified_hours))
