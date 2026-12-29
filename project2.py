import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, expon

# ---------- Settings (change these!) ----------
mu = 100          # mean response time (ms)
sigma = 15        # standard deviation (ms)
cond_x = 120      # normal part: the condition is X > cond_x
target_x = 130    # normal part: we want P(X > target_x | X > cond_x)

lam = 0.2         # failure rate (mean time to failure = 1 / lam)
cond_t = 5        # exponential part: the condition is T > cond_t
target_t = 8      # exponential part: we want P(T > target_t | T > cond_t)

# ---------- Part A: normal distribution ----------
p_less_100 = norm.cdf(100, mu, sigma)
p_gt_cond = norm.cdf(cond_x, mu, sigma)
p_gt_target = 1 - norm.cdf(target_x, mu, sigma)
p_between = norm.cdf(115, mu, sigma) - norm.cdf(15, mu, sigma)
p_cond_normal = p_gt_target * p_gt_cond

# ---------- Part B: exponential distribution ----------
scale = lam
p_fail_2 = expon.cdf(2, scale=scale)
p_gt_5 = 1 - expon.cdf(5, scale=scale)
p_5_to_10 = expon.cdf(10, scale=scale) - expon.cdf(5, scale=scale)
p_surv_cond = 1 - expon.cdf(cond_t, scale=scale)
p_surv_target = 1 - expon.cdf(target_t, scale=scale)
p_cond_exp = p_surv_target / p_surv_cond
p_memoryless = 1 - expon.cdf(target_t - cond_t, scale=scale)

# ---------- Print the numbers ----------
print(f"P(X < 100)                  = {p_less_100:.4f}")
print(f"P(X > {cond_x})                 = {p_gt_cond:.4f}")
print(f"P(X > {target_x})                 = {p_gt_target:.4f}")
print(f"P(85 < X < 115)             = {p_between:.4f}")
print(f"P(X > {target_x} | X > {cond_x})      = {p_cond_normal:.4f}")
print(f"P(T < 2)                    = {p_fail_2:.4f}")
print(f"P(T > 5)                    = {p_gt_5:.4f}")
print(f"P(5 < T < 10)               = {p_5_to_10:.4f}")
print(f"P(T > {target_t} | T > {cond_t})        = {p_cond_exp:.4f}")
print(f"P(T > {target_t - cond_t}) (memoryless check) = {p_memoryless:.4f}")

# ---------- Plots ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

xs = np.linspace(mu - 6 * sigma, mu + 6 * sigma, 4000)
pdf = norm.pdf(xs, mu, sigma)
axes[0, 0].plot(xs, pdf)
axes[0, 0].fill_between(xs, pdf, where=xs > cond_x, alpha=0.4)
axes[0, 0].set_title(f"Normal: P(X > {cond_x})")

cond_pdf = np.where(xs > cond_x, pdf, 0)
axes[0, 1].plot(xs, cond_pdf)
axes[0, 1].fill_between(xs, cond_pdf, alpha=0.4)
axes[0, 1].set_title(f"Normal: density given X > {cond_x}")
area = np.sum(cond_pdf) * (xs[1] - xs[0])
print(f"Area under conditional normal curve = {area:.4f}")

ts = np.linspace(0, 18, 400)
pdf_e = expon.pdf(ts, scale=scale)
axes[1, 0].plot(ts, pdf_e)
axes[1, 0].fill_between(ts, pdf_e, where=ts > cond_t, alpha=0.4)
axes[1, 0].set_title(f"Exponential: P(T > {cond_t})")

cond_pdf_e = np.where(ts > cond_t, pdf_e / p_surv_cond, 0)
axes[1, 1].plot(ts, cond_pdf_e)
axes[1, 1].fill_between(ts, cond_pdf_e, alpha=0.4)
axes[1, 1].set_title(f"Exponential: density given T > {cond_t}")

plt.tight_layout()
plt.show()
