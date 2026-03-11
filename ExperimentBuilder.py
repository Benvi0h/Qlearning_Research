from itertools import product
from typing import Self, Callable, Any
from pathlib import Path
import json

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
        self.metadata_output_file: str = "experiment_metadata.json"
        self.metadata_flag_file : str = "experiment_gen_flag.txt"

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

    def load_experiment_metadata(self) -> None:

        _ = (self.get_data_paths()
        .get_experiment_groups()   
        .construct_hyperparameter_dict())

        experiments : list[object] = []
        
        for dataset_type in self.dataset_paths.keys():
            csv_paths: list[str] = list(self.dataset_paths[dataset_type].keys())
            for path in csv_paths:
                for idx, perm in enumerate(self.hyper_dict):
                    experiment_entry : dict[str, object] = {}
                    for group in self.experiment_groups:
                        #write json storage logic.
                        experiment_entry = {
                        "dataset_type": dataset_type,
                        "dataset_path": path,
                        "hyperparameter_index": idx,
                        "hyperparameters": perm,
                        "experiment_group": group
                        }

                        experiments.append(experiment_entry)

        # Save to JSON
        output_path = Path(self.metadata_output_file)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(experiments, f, indent=4)



    def construct_hyperparameter_dict(self):
        episodes : list[int] = settings.dnn_model_training_hyperparameters.n_episodes
        batch_sizes : list[int] = settings.dnn_model_training_hyperparameters.batch_size
        performance_thresholds : list[float] = settings.dnn_model_training_hyperparameters.performance_threshold
        alphas : list[float] = settings.dnn_model_training_hyperparameters.alpha
        p_values : list[float] = settings.dnn_model_training_hyperparameters.wil_p_value

        combinations : list[dict[str, object]] = []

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
        metadata_file : Path = Path(self.metadata_output_file)   
        flag_file : Path = Path(self.metadata_flag_file).with_suffix(".flag")

        metadata_exists = metadata_file.exists() and metadata_file.stat().st_size > 0
        flag_exists = flag_file.exists()

        flag_value = False

        if flag_exists:
            with open(flag_file, "r") as f:
                content = f.read().strip().lower()
                flag_value = content == "true"

        # If either metadata missing or flag false → regenerate
        if not metadata_exists or not flag_value:
            print("Experiment metadata not found or incomplete. Generating metadata...")
            
            _= self.load_experiment_metadata()
            
            # write completion flag
            with open(flag_file, "w") as f:
                _ = f.write("true")

        else:
            print("Experiment metadata already generated.")
        return self             

    
    def build(self) -> None:
        _ = (self.check_experiments_loaded()
         .load_experiment_metadata()
        )
    
    def __get__(self, instance : Any, owner : type) -> Self | None:
        if inexperimentbuilderstance is None:
            return self
        else: 
            self.build()
            return None
