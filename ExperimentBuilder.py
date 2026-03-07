from itertools import product
from typing import Self  

from DNNClass import Reinforced_DNN 
from configs.config import settings
import numpy as np
from numpy.typing import NDArray

from Datasets.DatasetAccess import DataAccess

class Config:
    datasets : DataAccess = DataAccess()


class ExperimentBuilder():
    def __init__(self):
        self.config : Config = Config()
        self.dataset_paths : dict[str, dict[str, str]]  
        self.experiment_groups : list[dict[str, str | list[str]]]
        self.hyper_dict : list[dict[str, object]]

    def get_data_paths(self) -> Self:
        self.dataset_paths= self.config.datasets
        return self 

    def get_experiment_groups(self) -> Self:
        self.experiment_groups = [
            {"group": "G1", "sim_measure": ["ttest"], "drift_detector": ["ks"]},
            {"group": "G2", "sim_measure": ["mann_whitney"], "drift_detector": ["mann_whitney"]},
            {"group": "G3", "sim_measure": ["jarque_bera"], "drift_detector": ["chi_square"]},
            {"group": "G4", "sim_measure": ["cosine", "pearson"], "drift_detector": ["dtw", "frechet"]},
            {"group": "G5", "sim_measure": ["energy"], "drift_detector": ["cusum", "adf"]}
        ]
        return self

    def get_learner_object(self, batch_X : NDArray[np.float64 | np.int64]) -> Self:
        self.learner = Reinforced_DNN(settings.DNN_Model_config.state_space,
                            settings.DNN_Model_config.action_space,
                            input_dim = batch_X.shape[1], 
                            activation = settings.DNN_Model_config.activation, 
                            input_units = settings.DNN_Model_config.input_units,
                            learning_rate= settings.DNN_Model_config.learning_rate, 
                            discount_factor= settings.DNN_Model_config.discount_factor, 
                            exploration_rate= settings.DNN_Model_config.exploration_rate, 
                            exploration_decay= settings.DNN_Model_config.exploration_decay)
        return self

    def construct_hyperparameter_dict(self):

        episodes : list[int] = settings.DNN_Model_Training_hyperparameters.n_episodes
        batch_sizes : list[int] = settings.DNN_Model_Training_hyperparameters.batch_size
        performance_thresholds : list[float] = settings.DNN_Model_Training_hyperparameters.performance_threshold
        alphas : list[float] = settings.DNN_Model_Training_hyperparameters.alpha
        p_values : list[float] = settings.DNN_Model_Training_hyperparameters.wil_p_value

        combinations : list[dict[str, str]] = []

        for e, b, p, a, w in product(
            episodes,
            batch_sizes,
            performance_thresholds,
            alphas,
            p_values
        ):
            combinations.append({
                "episodes": e,
                "batch_size": b,
                "performance_threshold": p,
                "alpha": a,
                "wil_p_value": w
            })
        self.hyper_dict = combinations

        return self

    def check_experiments_loaded(self):
        pass

    def load_experiment_metadata(self):
        for dataset_type in self.dataset_paths.keys():
            csv_paths: list[str] = list(self.dataset_paths[dataset_type].keys())
            for path in csv_paths:
                for idx, perm in enumerate(self.hyper_dict):

                    for group in self.experiment_groups:
                        #write json storage logic.


