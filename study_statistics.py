import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def safe_pearson_correlation(a, b):
    """Return correlation, or None if either vector has zero standard deviation."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a, ddof=0) == 0 or np.std(b, ddof=0) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def mean_squared_error(x, y, w):
    residuals = w * x - y
    return float(np.mean(residuals ** 2))


def run_gradient_descent(x, y, learning_rate, iterations=100):
    """Run single-weight MSE gradient descent from w=0.0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = 0.0
    losses = []
    weights = []

    for _ in range(iterations):
        predictions = w * x
        gradient = (2.0 / len(x)) * np.sum(x * (predictions - y))
        w = w - learning_rate * gradient
        weights.append(w)

        loss = mean_squared_error(x, y, w)
        if np.isfinite(loss):
            losses.append(loss)
        else:
            losses.append(np.inf)
            break

    return w, losses, weights


def main():
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

    print("Original data statistics")
    print("Mean study hours:", np.mean(study_hours))
    print("Median study hours:", np.median(study_hours))
    print("Population variance of study hours:", np.var(study_hours, ddof=0))
    print("Sample variance of study hours:", np.var(study_hours, ddof=1))
    print("Population standard deviation of study_hours:", np.std(study_hours, ddof=0))
    print("Dot product:", np.dot(study_hours, quiz_marks))
    print("Population covariance:", np.cov(study_hours, quiz_marks, ddof=0)[0, 1])
    print("Pearson correlation:", np.corrcoef(study_hours, quiz_marks)[0, 1])

    print("\nOutlier experiment")
    modified_hours = study_hours.copy()
    modified_hours[-1] = 25.0

    original_mean = np.mean(study_hours)
    modified_mean = np.mean(modified_hours)
    original_median = np.median(study_hours)
    modified_median = np.median(modified_hours)
    original_variance = np.var(study_hours, ddof=0)
    modified_variance = np.var(modified_hours, ddof=0)

    print("Original mean:", original_mean)
    print("Modified mean:", modified_mean)
    print("Original median:", original_median)
    print("Modified median:", modified_median)
    print("Original population variance:", original_variance)
    print("Modified population variance:", modified_variance)
    print("Explanation: The outlier raises the mean and variance substantially because both use every observation and distance from the mean is squared. The median changes little or is unchanged because it is a positional statistic.")

    print("\nConstant vector experiment")
    constant_vector = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    print("Constant vector:", constant_vector)
    print("Standard deviation:", np.std(constant_vector, ddof=0))
    correlation = safe_pearson_correlation(constant_vector, quiz_marks)
    print("Correlation:", correlation if correlation is not None else "Undefined (safe result: None)")

    print("\nGradient descent comparison")
    learning_rates = [0.01, 0.05, 0.1, 0.3]
    plt.figure(figsize=(9, 6))

    for rate in learning_rates:
        final_w, losses, _ = run_gradient_descent(study_hours, quiz_marks, rate)
        iterations = np.arange(1, len(losses) + 1)
        finite_losses = np.array(losses)
        finite_losses = np.where(np.isfinite(finite_losses), finite_losses, np.nan)
        print(f"Learning rate {rate}: final w = {final_w:.6f}, loss = {mean_squared_error(study_hours, quiz_marks, final_w) if np.isfinite(final_w) else np.nan:.6f}, finite loss samples = {len(losses)}")
        plt.plot(iterations, finite_losses, label=f"rate = {rate}")

    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error")
    plt.title("Single-Weight Gradient Descent Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(__file__).with_name("loss_plot.png"), dpi=150)
    print("Saved plot:", Path(__file__).with_name("loss_plot.png"))


if __name__ == "__main__":
    main()
