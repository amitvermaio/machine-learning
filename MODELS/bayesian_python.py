import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

# Dataset: Email spam detection
# We want to estimate P(Spam | email contains "free")
emails_data = {
    'email_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    'contains_free': [1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
    'is_spam': [1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(emails_data)
print("=" * 60)
print("BAYESIAN INFERENCE: SPAM DETECTION")
print("=" * 60)
print("\nDataset:")
print(df)
print(f"\nTotal emails: {len(df)}")
print(f"Emails with 'free': {df['contains_free'].sum()}")
print(f"Spam emails: {df['is_spam'].sum()}")

# Filter emails that contain "free"
emails_with_free = df[df['contains_free'] == 1]
spam_count = emails_with_free['is_spam'].sum()
total_count = len(emails_with_free)

print(f"\nAmong emails with 'free':")
print(f"  Spam: {spam_count}")
print(f"  Total: {total_count}")

# ============================================
# BAYESIAN ANALYSIS
# ============================================

# Step 1: Define Prior
# Beta(alpha, beta) distribution - conjugate prior for binomial likelihood
prior_alpha = 2  # weak prior belief
prior_beta = 2
print(f"\n{'=' * 60}")
print("STEP 1: PRIOR DISTRIBUTION")
print(f"{'=' * 60}")
print(f"Using Beta({prior_alpha}, {prior_beta}) as prior")
print(f"Prior mean: {prior_alpha / (prior_alpha + prior_beta):.3f}")

# Step 2: Likelihood
# Observed data: spam_count successes out of total_count trials
print(f"\n{'=' * 60}")
print("STEP 2: LIKELIHOOD")
print(f"{'=' * 60}")
print(f"Observed: {spam_count} spam out of {total_count} emails with 'free'")
print(f"Likelihood: Binomial(n={total_count}, k={spam_count})")

# Step 3: Posterior
# Beta distribution is conjugate to binomial
# Posterior: Beta(alpha + successes, beta + failures)
posterior_alpha = prior_alpha + spam_count
posterior_beta = prior_beta + (total_count - spam_count)

print(f"\n{'=' * 60}")
print("STEP 3: POSTERIOR DISTRIBUTION")
print(f"{'=' * 60}")
print(f"Posterior: Beta({posterior_alpha}, {posterior_beta})")
posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)
posterior_mode = (posterior_alpha - 1) / (posterior_alpha + posterior_beta - 2) if posterior_alpha > 1 and posterior_beta > 1 else None

print(f"\nPosterior Statistics:")
print(f"  Mean: {posterior_mean:.3f}")
if posterior_mode:
    print(f"  Mode: {posterior_mode:.3f}")

# Credible interval (Bayesian confidence interval)
credible_interval = stats.beta.interval(0.95, posterior_alpha, posterior_beta)
print(f"  95% Credible Interval: [{credible_interval[0]:.3f}, {credible_interval[1]:.3f}]")

# ============================================
# VISUALIZATION
# ============================================

# Create probability range
p = np.linspace(0, 1, 1000)

# Calculate distributions
prior = stats.beta.pdf(p, prior_alpha, prior_beta)
posterior = stats.beta.pdf(p, posterior_alpha, posterior_beta)

# Likelihood (normalized for visualization)
likelihood = stats.binom.pmf(spam_count, total_count, p)
likelihood = likelihood / likelihood.max() * posterior.max()  # scale for comparison

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Bayesian Inference: Spam Detection', fontsize=16, fontweight='bold')

# Plot 1: Prior Distribution
axes[0, 0].plot(p, prior, 'b-', lw=2, label=f'Beta({prior_alpha}, {prior_beta})')
axes[0, 0].fill_between(p, prior, alpha=0.3)
axes[0, 0].axvline(prior_alpha / (prior_alpha + prior_beta), color='r', linestyle='--', label='Prior Mean')
axes[0, 0].set_title('Prior Distribution', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('P(Spam | "free")')
axes[0, 0].set_ylabel('Density')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Likelihood
axes[0, 1].plot(p, likelihood, 'orange', lw=2, label=f'Binomial({total_count}, {spam_count})')
axes[0, 1].fill_between(p, likelihood, alpha=0.3, color='orange')
axes[0, 1].axvline(spam_count / total_count, color='r', linestyle='--', label='MLE')
axes[0, 1].set_title('Likelihood Function (scaled)', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('P(Spam | "free")')
axes[0, 1].set_ylabel('Likelihood (scaled)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Posterior Distribution
axes[1, 0].plot(p, posterior, 'g-', lw=2, label=f'Beta({posterior_alpha}, {posterior_beta})')
axes[1, 0].fill_between(p, posterior, alpha=0.3, color='green')
axes[1, 0].axvline(posterior_mean, color='r', linestyle='--', label=f'Posterior Mean: {posterior_mean:.3f}')
axes[1, 0].axvline(credible_interval[0], color='gray', linestyle=':', label='95% Credible Interval')
axes[1, 0].axvline(credible_interval[1], color='gray', linestyle=':')
axes[1, 0].set_title('Posterior Distribution', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('P(Spam | "free")')
axes[1, 0].set_ylabel('Density')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: All Together
axes[1, 1].plot(p, prior, 'b-', lw=2, label='Prior', alpha=0.7)
axes[1, 1].plot(p, likelihood, 'orange', lw=2, label='Likelihood (scaled)', alpha=0.7)
axes[1, 1].plot(p, posterior, 'g-', lw=2, label='Posterior', alpha=0.7)
axes[1, 1].axvline(posterior_mean, color='r', linestyle='--', label=f'Posterior Mean: {posterior_mean:.3f}')
axes[1, 1].set_title('Prior × Likelihood = Posterior', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('P(Spam | "free")')
axes[1, 1].set_ylabel('Density')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('bayesian_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n{'=' * 60}")
print("Plot saved as 'bayesian_analysis.png'")
print(f"{'=' * 60}")
plt.show()

# ============================================
# SEQUENTIAL BAYESIAN UPDATE
# ============================================

print(f"\n{'=' * 60}")
print("SEQUENTIAL BAYESIAN UPDATES")
print(f"{'=' * 60}")

# Start with initial prior
alpha = prior_alpha
beta = prior_beta

fig2, ax = plt.subplots(figsize=(12, 6))
colors = plt.cm.viridis(np.linspace(0, 1, len(emails_with_free) + 1))

# Plot initial prior
prior_dist = stats.beta.pdf(p, alpha, beta)
ax.plot(p, prior_dist, lw=2, label=f'Prior: Beta({alpha}, {beta})', color=colors[0])

print(f"\nInitial Prior: Beta({alpha}, {beta}), Mean = {alpha/(alpha+beta):.3f}")

# Update with each observation
for i, (idx, row) in enumerate(emails_with_free.iterrows(), 1):
    # Update parameters based on observation
    if row['is_spam'] == 1:
        alpha += 1  # success
    else:
        beta += 1   # failure
    
    # Calculate and plot updated posterior
    posterior_dist = stats.beta.pdf(p, alpha, beta)
    ax.plot(p, posterior_dist, lw=2, label=f'After {i} obs: Beta({alpha}, {beta})', 
            color=colors[i], alpha=0.8)
    
    mean = alpha / (alpha + beta)
    print(f"After observation {i} (spam={row['is_spam']}): Beta({alpha}, {beta}), Mean = {mean:.3f}")

ax.set_title('Sequential Bayesian Updates', fontsize=14, fontweight='bold')
ax.set_xlabel('P(Spam | "free")', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.legend(loc='upper left', fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('sequential_updates.png', dpi=300, bbox_inches='tight')
print(f"\nSequential updates plot saved as 'sequential_updates.png'")
plt.show()

# ============================================
# COMPARISON WITH FREQUENTIST APPROACH
# ============================================

print(f"\n{'=' * 60}")
print("COMPARISON: BAYESIAN vs FREQUENTIST")
print(f"{'=' * 60}")

# Frequentist: Maximum Likelihood Estimate
mle = spam_count / total_count
# Frequentist confidence interval (using normal approximation)
se = np.sqrt(mle * (1 - mle) / total_count)
freq_ci = (mle - 1.96 * se, mle + 1.96 * se)

print(f"\nFrequentist Approach:")
print(f"  MLE: {mle:.3f}")
print(f"  95% Confidence Interval: [{freq_ci[0]:.3f}, {freq_ci[1]:.3f}]")

print(f"\nBayesian Approach:")
print(f"  Posterior Mean: {posterior_mean:.3f}")
print(f"  95% Credible Interval: [{credible_interval[0]:.3f}, {credible_interval[1]:.3f}]")

print(f"\nKey Difference:")
print(f"  - Frequentist: Fixed parameter, random data")
print(f"  - Bayesian: Random parameter, fixed data")
print(f"  - Bayesian incorporates prior knowledge and uncertainty")

print(f"\n{'=' * 60}")
print("ANALYSIS COMPLETE!")
print(f"{'=' * 60}")