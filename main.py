"""
Separable logistic regression on MNIST (digits 0 vs 8)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit
from torchvision import datasets


# Fix the random seed so the results are reproducible
#np.random.seed(0)

# k is chosen to set the number of iterations. The silver schedule requires T = 2^k - 1
k = 15
T = 2**k - 1

# Load MNIST dataset
train_dataset = datasets.MNIST('./data', train=True, download=True)
images = train_dataset.data.numpy() # All 60,000 images each 28 x 28 pixels
labels = train_dataset.targets.numpy() # Corresponding digit (0-9) for each image

# Only considering digits 0 and 8.
zero_or_eight = np.where((labels == 0) | (labels == 8))[0]
sample = np.random.choice(zero_or_eight, size=1000, replace=False) # Randomly select 1000 images that are either 0 or 8

# Flatten each 28 x 28 image into a row vector and scale the pixels to [0, 1] by dividing by 255 (max brightness)
X = images[sample].reshape(1000, 784) / 255

# Normalize each image, ||x_i|| <= 1
max_norm = np.linalg.norm(X, axis=1).max()
X = X / max_norm

# Digit 0 is labelled +1 and digit 8 is labelled -1
y = np.where(labels[sample] == 0, 1.0, -1.0)

# Matrix: n = 1000 images (rows), d = 784 pixels (columns)
n, d = X.shape


# Logistic loss: L(w) = (1/n) * ∑ ln(1 + exp(-y_i * x_i^⊤ w))
def loss(w):
    # logaddexp(0, a) = ln(1 + exp(a))
    ln_function = np.logaddexp(0, -(y * (X @ w)))

    # Average over all images
    return np.mean(ln_function)


# Gradient of the logistic loss: ∇L(w) = −(1/n) ∑ y_i x_i σ(-y_i * x_i^⊤ w)
def gradient(w):
    # Chain rule with u = y_i * x_i^⊤ w
    # d_loss/du = -1/(1+exp(u)) = −σ(−u), where expit is the sigmoid σ
    d_loss_d_u = -expit(-(y * (X @ w)))

    # du/dw = y * x, then add up all the images
    d_loss_d_w = X.T @ (y * d_loss_d_u)

    # Average over the images
    return d_loss_d_w / n


# Smoothness constant for logistic regression: L = λ_max(X^⊤X) / (4n)
eigenvalues = np.linalg.eigvalsh(X.T @ X)  # Calculates eigenvalues from smallest to largest for a symmetric matrix
largest_eigenvalue = eigenvalues[-1]
L = largest_eigenvalue / (4 * n)


# Step size 1/L, used by small-step GD, NAG and the silver schedule
eta_small = 1 / L


# Gradient descent with one step size per iteration (small-step, large-step and silver)
def gradient_descent(step_sizes):
    w = np.zeros(d)

    # Starting loss
    log_reg_loss = []
    log_reg_loss.append(loss(w))

    for eta in step_sizes:
        # Update the weights
        w = w - eta * gradient(w)
        log_reg_loss.append(loss(w))
    return log_reg_loss


# Small-step GD: eta = 1/L. Constant throughout all iterations.
small_step_sizes = [eta_small] * T
small_step_loss = gradient_descent(small_step_sizes)


# Large-step GD: constant eta = c * T, following eta = Θ(T)
c = 2  # Chosen
large_step_size = c * T
large_step_sizes = [large_step_size] * T
large_step_loss = gradient_descent(large_step_sizes)


# Nesterov's accelerated gradient (NAG)
# w_{t+1} = w_t − eta * p_t
# p_t = beta * p_{t-1} + ∇L(w_t − eta * beta * p_{t-1})
w = np.zeros(d)
p = np.zeros(d)
nag_loss = [loss(w)]
# Start at t = 1 so that the first beta is 0
for t in range(1, T + 1):
    # Momentum parameter for logistic regression
    beta = (t - 1) / (t + 2)

    # Look-ahead point
    look_ahead = w - eta_small * beta * p

    # Update the momentum using the gradient at the look-ahead point
    p = beta * p + gradient(look_ahead)

    # Update the weights
    w = w - eta_small * p
    nag_loss.append(loss(w))


# Silver schedule: step size = h_t / L, where h_t = 1 + rho^(nu(t) - 1)
rho = 1 + np.sqrt(2)  # Silver ratio
silver_step_sizes = []
# Start at t = 1, since t = 0 would loop forever
for t in range(1, T + 1):
    # nu(t) (2-adic valuation): number of times t can be halved before it is odd
    nu = 0
    while t % 2 == 0:
        t = t // 2
        nu += 1
    h = 1 + rho**(nu - 1)
    silver_step_sizes.append(h * eta_small)

silver_loss = gradient_descent(silver_step_sizes)


# Plot on a log scale. log(0) is undefined, so the x-axis is iteration + 1
plt.figure()
plt.loglog(range(1, T + 2), small_step_loss, '-', label="Small-step GD")
plt.loglog(range(1, T + 2), large_step_loss, '--', label="Large-step GD")
plt.loglog(range(1, T + 2), nag_loss, '-.', label="NAG")
plt.loglog(range(1, T + 2), silver_loss, ':', label="Silver schedule")
plt.xlabel("Iteration")
plt.ylabel("Training loss")
plt.title("Training Loss vs Iterations")
plt.legend()
plt.grid(True)
plt.savefig("loss_comparison.png", dpi=300)
plt.show()
