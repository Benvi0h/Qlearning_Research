import numpy as np
from scipy.stats import ks_2samp, chi2_contingency, mannwhitneyu
from statsmodels.tsa.stattools import adfuller
from scipy.spatial.distance import euclidean


class DriftDetectorsClass:
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    # -----------------------------
    # Kolmogorov–Smirnov Test
    # -----------------------------
    def ks_test(self, ref, cur):
        stat, p = ks_2samp(ref, cur)
        return {
            "detector": "KS-Test",
            "statistic": stat,
            "p_value": p,
            "drift": p < self.alpha
        }

    # -----------------------------
    # Chi-Square Test (binned)
    # -----------------------------
    def chi_square(self, ref, cur, bins=10):
        ref_hist, bin_edges = np.histogram(ref, bins=bins)
        cur_hist, _ = np.histogram(cur, bins=bin_edges)

        # Avoid zero-frequency issues
        ref_hist += 1
        cur_hist += 1

        chi2, p, _, _ = chi2_contingency([ref_hist, cur_hist])
        return {
            "detector": "Chi-Square",
            "statistic": chi2,
            "p_value": p,
            "drift": p < self.alpha
        }

    # -----------------------------
    # Mann–Whitney U Test
    # -----------------------------
    def man_whitney(self, ref, cur):
        stat, p = mannwhitneyu(ref, cur, alternative="two-sided")
        return {
            "detector": "Mann-Whitney U",
            "statistic": stat,
            "p_value": p,
            "drift": p < self.alpha
        }

    # -----------------------------
    # Offline CUSUM
    # -----------------------------
    def cumsum_offline(self, ref, cur, threshold=5.0):
        mean_ref = np.mean(ref)
        std_ref = np.std(ref) + 1e-8

        standardized = (cur - mean_ref) / std_ref
        cumsum = np.cumsum(standardized)

        stat = np.max(np.abs(cumsum))
        return {
            "detector": "CUSUM",
            "statistic": stat,
            "p_value": None,
            "drift": stat > threshold
        }

    # -----------------------------
    # Augmented Dickey–Fuller Test
    # (applied on concatenated series)
    # -----------------------------
    def adf(self, series):
        series = np.asarray(series)

        if series.ndim == 2:
            series = np.mean(series, axis=1)

        if np.all(series == series[0]):
            return {"detector": "ADF", "statistic": 0.0, "p_value": 1.0, "drift": False}

        stat, p, _, _, _, _ = adfuller(series)

        return {
            "detector": "ADF",
            "statistic": stat,
            "p_value": p,
            "drift": p > self.alpha
        }

    # -----------------------------
    # Dynamic Time Warping (simple)
    # -----------------------------
    def dtw(self, ref, cur, threshold=None):
        n, m = len(ref), len(cur)

        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.linalg.norm(ref[i - 1] - cur[j - 1])

                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i - 1, j],     # insertion
                    dtw_matrix[i, j - 1],     # deletion
                    dtw_matrix[i - 1, j - 1]  # match
                )

        distance = dtw_matrix[n, m]
        drift = threshold is not None and distance > threshold

        return {
            "detector": "DTW",
            "statistic": distance,
            "p_value": None,
            "drift": drift
        }
    # -----------------------------
    # Fréchet Distance (discrete)
    # -----------------------------
    def frechet(self, ref, cur, threshold=None):
        ref = np.asarray(ref)
        cur = np.asarray(cur)

        n, m = len(ref), len(cur)
        ca = np.full((n, m), -1.0)

        def c(i, j):
            if ca[i, j] > -1:
                return ca[i, j]
            d = np.linalg.norm(ref[i] - cur[j])
            if i == 0 and j == 0:
                ca[i, j] = d
            elif i > 0 and j == 0:
                ca[i, j] = max(c(i - 1, 0), d)
            elif i == 0 and j > 0:
                ca[i, j] = max(c(0, j - 1), d)
            else:
                ca[i, j] = max(
                    min(
                        c(i - 1, j),
                        c(i - 1, j - 1),
                        c(i, j - 1),
                    ),
                    d,
                )
            return ca[i, j]

        dist = c(n - 1, m - 1)
        drift = threshold is not None and dist > threshold

        return {
            "detector": "Frechet",
            "statistic": dist,
            "p_value": None,
            "drift": drift
        }

    # -----------------------------
    # Unified interface
    # -----------------------------
    def get_drift_detector(self, name, **kwargs):
        detectors = {
            "ks": self.ks_test,
            "chi_square": self.chi_square,
            "mann_whitney": self.man_whitney,
            "cusum": self.cumsum_offline,
            "adf": self.adf,
            "dtw": self.dtw,
            "frechet": self.frechet,
        }

        if name not in detectors:
            raise ValueError(f"Unknown detector: {name}")

        return detectors[name](**kwargs)
