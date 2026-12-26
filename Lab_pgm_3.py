"""
Lab Program 3: Continuous Probability Distributions — Normal, Exponential & Central Limit Theorem
Course: Statistical Data Analysis & Visualization Lab (1BAIL307A)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def normal_quality_control(mu=10.0, sigma=0.05, lsl=9.90, usl=10.10, selected_x=10.0):
    """Module 1: Normal Distribution — Manufacturing Quality Control."""
    if sigma <= 0:
        raise ValueError("Standard deviation (sigma) must be positive.")
    if lsl >= usl:
        raise ValueError("Lower specification limit (LSL) must be less than USL.")

    dist = stats.norm(loc=mu, scale=sigma)
    pdf_val = dist.pdf(selected_x)
    p_within = dist.cdf(usl) - dist.cdf(lsl)
    p_below = dist.cdf(lsl)
    p_above = 1.0 - dist.cdf(usl)
    pct_defective = (p_below + p_above) * 100.0

    print("=== Normal Distribution: Shaft Diameter Quality Control ===")
    print(f"Parameters: mu = {mu} mm, sigma = {sigma} mm, LSL = {lsl} mm, USL = {usl} mm")
    print(f"PDF at selected diameter ({selected_x:.2f} mm): {pdf_val:.4f} mm^-1")
    print(f"P({lsl:.2f} <= X <= {usl:.2f}) = {p_within:.6f} ({p_within*100:.4f}%)")
    print(f"P(X < {lsl:.2f})           = {p_below:.6f} ({p_below*100:.4f}%)")
    print(f"P(X > {usl:.2f})          = {p_above:.6f} ({p_above*100:.4f}%)")
    print(f"Expected defective %  = {pct_defective:.4f}%\n")
    return dist, p_within, p_below, p_above


def exponential_interarrival(lam_per_min=12.0, t1_sec=5.0, t2_sec=8.0):
    """Module 2: Exponential Distribution — Cloud Request Inter-arrival Time.
    Assumes a constant-rate Poisson arrival process (inter-arrival time != server response time).
    """
    if lam_per_min <= 0:
        raise ValueError("Arrival rate lambda must be positive.")
    if t1_sec < 0 or t2_sec < t1_sec:
        raise ValueError("Require 0 <= t1 <= t2.")

    lam_sec = lam_per_min / 60.0
    mean_sec = 1.0 / lam_sec
    var_sec = 1.0 / (lam_sec ** 2)
    p_le = 1.0 - np.exp(-lam_sec * t1_sec)
    p_gt = np.exp(-lam_sec * t1_sec)
    p_cond = np.exp(-lam_sec * (t2_sec - t1_sec))

    print("=== Exponential Distribution: Cloud Request Inter-arrival Time ===")
    print(f"Arrival rate lambda = {lam_per_min} req/min ({lam_sec:.4f} req/s)")
    print(f"Mean inter-arrival time = 1/lambda = {mean_sec:.4f} s ({1.0/lam_per_min:.4f} min)")
    print(f"Variance = 1/lambda^2 = {var_sec:.4f} s^2 ({1.0/(lam_per_min**2):.6f} min^2)")
    print(f"P(T <= {t1_sec:.0f} s) = {p_le:.6f} ({p_le*100:.2f}%)")
    print(f"P(T > {t1_sec:.0f} s)  = {p_gt:.6f} ({p_gt*100:.2f}%)")
    print(f"Memoryless Check: P(T > {t2_sec:.0f} | T > {t1_sec:.0f}) = {p_cond:.6f} vs P(T > {t2_sec - t1_sec:.0f}) = {p_cond:.6f}\n")
    return lam_sec, mean_sec, p_le, p_gt


def clt_warehouse_simulation(scale_min=10.0, sample_sizes=(1, 5, 15, 30, 50), num_samples=3000, seed=42):
    """Module 3: Central Limit Theorem — Warehouse Processing Time."""
    np.random.seed(seed)
    population = np.random.exponential(scale=scale_min, size=100000)

    print("=== Central Limit Theorem: Warehouse Processing Time ===")
    print(f"Population (Exponential, mean={scale_min} min): emp mean={population.mean():.4f} min, std={population.std():.4f} min")
    clt_means = {}
    for n in sample_sizes:
        means = np.array([np.mean(np.random.choice(population, size=n, replace=True)) for _ in range(num_samples)])
        clt_means[n] = means
        print(f"n={n:>2}: Mean of Xbar={means.mean():.4f}, Sim SE={means.std():.4f}, Th SE={scale_min/np.sqrt(n):.4f}, Skew={stats.skew(means):.4f}")
    return clt_means


def plot_results(mu=10.0, sigma=0.05, lsl=9.90, usl=10.10, lam_sec=0.2, t1_sec=5.0, clt_means=None, scale_min=10.0):
    norm_dist = stats.norm(loc=mu, scale=sigma)
    p_within = norm_dist.cdf(usl) - norm_dist.cdf(lsl)
    p_below = norm_dist.cdf(lsl)
    p_above = 1.0 - norm_dist.cdf(usl)
    p_le = 1.0 - np.exp(-lam_sec * t1_sec)
    p_gt = np.exp(-lam_sec * t1_sec)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x_norm = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 400)
    y_norm = norm_dist.pdf(x_norm)
    axes[0].plot(x_norm, y_norm, 'k-', lw=1.8, label='Normal PDF')
    axes[0].fill_between(x_norm, y_norm, where=(x_norm >= lsl) & (x_norm <= usl), color='#2e7d32', alpha=0.35, label=f'Acceptable ({p_within*100:.2f}%)')
    axes[0].fill_between(x_norm, y_norm, where=(x_norm < lsl), color='#c62828', alpha=0.55, label=f'Below LSL ({p_below*100:.2f}%)')
    axes[0].fill_between(x_norm, y_norm, where=(x_norm > usl), color='#e65100', alpha=0.55, label=f'Above USL ({p_above*100:.2f}%)')
    axes[0].axvline(lsl, color='#c62828', ls='--', lw=1.2)
    axes[0].axvline(usl, color='#e65100', ls='--', lw=1.2)
    axes[0].set_title('Normal PDF: Shaft Diameter QC')
    axes[0].set_xlabel('Diameter (mm)')
    axes[0].set_ylabel('Probability Density')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    x_exp = np.linspace(0, 25, 400)
    y_exp = lam_sec * np.exp(-lam_sec * x_exp)
    axes[1].plot(x_exp, y_exp, '#1b365d', lw=1.8, label=f'Exp(lambda={lam_sec:.2f}/s)')
    axes[1].fill_between(x_exp, y_exp, where=(x_exp <= t1_sec), color='#4682b4', alpha=0.4, label=f'P(T<={t1_sec:.0f}s)={p_le:.3f}')
    axes[1].fill_between(x_exp, y_exp, where=(x_exp > t1_sec), color='#d97706', alpha=0.25, label=f'P(T>{t1_sec:.0f}s)={p_gt:.3f}')
    axes[1].axvline(1.0 / lam_sec, color='#8b1a1a', ls='--', lw=1.2, label=f'Mean={1.0/lam_sec:.1f}s')
    axes[1].set_title('Exponential PDF: Inter-arrival Time')
    axes[1].set_xlabel('Time (seconds)')
    axes[1].set_ylabel('Probability Density')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.show()

    if clt_means:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        for ax, n_c, col in zip(axes, [1, 15, 50], ['#8b1a1a', '#1b365d', '#2e7d32']):
            ms = clt_means[n_c]
            ax.hist(ms, bins=35, density=True, color=col, alpha=0.55, edgecolor='white')
            xg = np.linspace(ms.min(), ms.max(), 200)
            ax.plot(xg, stats.norm.pdf(xg, scale_min, scale_min / np.sqrt(n_c)), 'k--', lw=1.4, label='Normal Approx.')
            ax.set_title(f'Sample Mean Dist. (n={n_c})')
            ax.set_xlabel('Sample Mean Time (min)')
            ax.set_ylabel('Density')
            ax.legend(fontsize=7.5)
            ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    normal_quality_control()
    lam_sec, _, _, _ = exponential_interarrival()
    clt_means = clt_warehouse_simulation()
    plot_results(lam_sec=lam_sec, clt_means=clt_means)