import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import weibull_min, burr
import warnings

warnings.filterwarnings("ignore")

# Read data
dataset1 = pd.read_csv('GL_PFOS.csv').sort_values(by="Toxicity")
dataset2 = pd.read_csv('GL_PFOA.csv').sort_values(by="Toxicity")

def fit_and_plot(df, dist, dist_name, color, ax, n_boot=200):
    tox = df['Toxicity'].values
    cum_freq = df['CumulativeFrequency'].values
    xmin = max(tox.min() * 0.5, 1e-8)
    xmax = tox.max() * 2
    x_plot = np.linspace(xmin, xmax, 500)

    # Model fit
    params = dist.fit(tox, floc=0)
    cdf_fit = dist.cdf(x_plot, *params)
    y_pred = dist.cdf(tox, *params)
    hc5 = max(dist.ppf(0.05, *params), 0)

    rmse = np.sqrt(mean_squared_error(cum_freq, y_pred))
    r2 = r2_score(cum_freq, y_pred)

    # Curve drawing
    ax.plot(x_plot, cdf_fit, color=color, lw=2,
            label=f"{dist_name} (R²={r2:.3f}, RMSE={rmse:.3f})")
    ax.scatter(tox, cum_freq, color=color, edgecolor='black')

    # Confidence interval
    cdf_boot = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        sample_idx = rng.choice(len(tox), size=len(tox), replace=True)
        sample_tox = tox[sample_idx]
        try:
            boot_params = dist.fit(sample_tox, floc=0)
            boot_cdf = dist.cdf(x_plot, *boot_params)
            cdf_boot.append(boot_cdf)
        except:
            continue

    if len(cdf_boot) > 0:
        cdf_boot = np.array(cdf_boot)
        lower = np.percentile(cdf_boot, 2.5, axis=0)
        upper = np.percentile(cdf_boot, 97.5, axis=0)
        ax.fill_between(x_plot, lower, upper, color=color, alpha=0.2, label="95% CI")

# Ploting
mpl.rcParams['font.family'] = 'Arial'
fig, ax = plt.subplots(figsize=(7, 5))
fit_and_plot(dataset1, weibull_min, "PFOS", "blue", ax)
fit_and_plot(dataset2, burr, "PFOA", "red", ax)

ax.set_xlabel("Toxicity values")
ax.set_ylabel("Cumulative Frequency")
ax.set_xlabel("Toxicity values", fontsize=16)
ax.set_ylabel("Cumulative Frequency", fontsize=16)
ax.tick_params(axis='both', which='major', labelsize=16)

ax.legend()
plt.tight_layout()
plt.savefig("SSD_with_CI.jpg", dpi=600)
plt.show()
