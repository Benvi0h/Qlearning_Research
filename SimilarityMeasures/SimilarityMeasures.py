import numpy as np
from scipy.stats import (
    ttest_ind,
    ks_2samp,
    mannwhitneyu,
    pearsonr,
    jarque_bera
)
from scipy.stats import energy_distance
from scipy.spatial.distance import cosine

class SimilarityMeasuresClass:
    def __init__(self):
        pass

    # --------------------------------------------------
    # 1. Energy Distance with Binning
    # --------------------------------------------------
    def energy_binning(
        self,
        current_data,
        ref_data,
        wil_p_value=0.1,
        bins=10
    ):
        distances = []

        for i in range(current_data.shape[1]):
            hist_cur, edges = np.histogram(current_data[:, i], bins=bins)
            hist_ref, _ = np.histogram(ref_data[:, i], bins=edges)

            dist = energy_distance(hist_cur, hist_ref)
            distances.append(dist)

        distances = np.array(distances)
        similar_columns = np.sum(distances <= wil_p_value)

        return {
            "measure": "energy_binning",
            "statistic": distances,
            "p_value": None,
            "similar_columns": int(similar_columns)
        }

    # --------------------------------------------------
    # 2. Jarque–Bera (distribution shape similarity)
    # --------------------------------------------------
    def jaque_bera(self, current_data, ref_data, wil_p_value=0.05):

        current_data = np.atleast_2d(current_data)
        ref_data = np.atleast_2d(ref_data)

        jb_stats = []
        pvals = []

        n_features = current_data.shape[1]

        for i in range(n_features):
            # Returns a tuple: (statistic, pvalue)
            stat_cur, p_cur = jarque_bera(current_data[:, i])
            stat_ref, p_ref = jarque_bera(ref_data[:, i])

            # difference in JB statistics
            diff = abs(stat_cur - stat_ref)
            jb_stats.append(diff)

            # conservative similarity proxy
            pvals.append(min(p_cur, p_ref))

        jb_stats = np.array(jb_stats)
        pvals = np.array(pvals)

        similar_columns = int(np.sum(pvals >= wil_p_value))

        return {
            "measure": "jarque_bera",
            "statistic": jb_stats,
            "p_value": pvals,
            "similar_columns": similar_columns
        }

    # --------------------------------------------------
    # 3. Student T-Test
    # --------------------------------------------------
    def ttest(self, current_data, ref_data, wil_p_value=0.05):
        res = ttest_ind(
            a=current_data,
            b=ref_data,
            axis=0,
            equal_var=True
        )

        similar_columns = np.sum(res.pvalue >= wil_p_value)

        return {
            "measure": "ttest",
            "statistic": res.statistic,
            "p_value": res.pvalue,
            "similar_columns": int(similar_columns)
        }

    # --------------------------------------------------
    # Existing ones (for completeness)
    # --------------------------------------------------
    def ks_test(self, current_data, ref_data, wil_p_value=0.05):
        stats, pvals = zip(*[
            ks_2samp(current_data[:, i], ref_data[:, i])
            for i in range(current_data.shape[1])
        ])
        pvals = np.array(pvals)
        similar_columns = np.sum(pvals >= wil_p_value)

        return {
            "measure": "ks_test",
            "statistic": np.array(stats),
            "p_value": pvals,
            "similar_columns": int(similar_columns)
        }

    def man_whitney(self, current_data, ref_data, wil_p_value=0.05):
        stats, pvals = zip(*[
            mannwhitneyu(
                current_data[:, i],
                ref_data[:, i],
                alternative="two-sided"
            )
            for i in range(current_data.shape[1])
        ])
        pvals = np.array(pvals)
        similar_columns = np.sum(pvals >= wil_p_value)

        return {
            "measure": "mann_whitney",
            "statistic": np.array(stats),
            "p_value": pvals,
            "similar_columns": int(similar_columns)
        }

    def pearson_corr(self, current_data, ref_data, wil_p_value=0.8):
        corrs = np.array([
            pearsonr(current_data[:, i], ref_data[:, i])[0]
            for i in range(current_data.shape[1])
        ])

        similar_columns = np.sum(np.abs(corrs) >= wil_p_value)

        return {
            "measure": "pearson_corr",
            "statistic": corrs,
            "p_value": None,
            "similar_columns": int(similar_columns)
        }

    def cosine_similarity(self, current_data, ref_data, wil_p_value=0.9):
        sims = np.array([
            1 - cosine(current_data[:, i], ref_data[:, i])
            for i in range(current_data.shape[1])
        ])

        similar_columns = np.sum(sims >= wil_p_value)

        return {
            "measure": "cosine_similarity",
            "statistic": sims,
            "p_value": None,
            "similar_columns": int(similar_columns)
        }

    # --------------------------------------------------
    # Selector (switch-case)
    # --------------------------------------------------
    def get_similarity_measure(
        self,
        measure_name,
        current_data,
        ref_data,
        wil_p_value=0.05,
        **kwargs
    ):
        match measure_name:

            case "ttest":
                return self.ttest(current_data, ref_data, wil_p_value)

            case "ks":
                return self.ks_test(current_data, ref_data, wil_p_value)

            case "mann_whitney":
                return self.man_whitney(current_data, ref_data, wil_p_value)

            case "pearson":
                return self.pearson_corr(current_data, ref_data, wil_p_value)

            case "cosine":
                return self.cosine_similarity(current_data, ref_data, wil_p_value)

            case "energy":
                return self.energy_binning(
                    current_data,
                    ref_data,
                    wil_p_value,
                    **kwargs
                )

            case "jarque_bera":
                return self.jaque_bera(
                    current_data,
                    ref_data,
                    wil_p_value
                )

            case _:
                raise ValueError(f"Unknown similarity measure: {measure_name}")
