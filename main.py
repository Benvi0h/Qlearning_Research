import pandas as pd 
import tensorflow as tf
import os
from itertools import product
from typing import Self, Any 

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
tf.config.optimizer.set_jit(False)
    
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("float32")

from DNNClass import Reinforced_DNN 
from Datasets.DatasetAccess import DataAccess
from config import settings

DATASET_STORAGE_DIR = "./Dataset_store/"

class Config:
    datasets : DataAccess = DataAccess()

class QlearningTrainer():
    def __init__(self):
        self.config : Config = Config()
        self.dataset_paths : dict[str, dict[str, str]]  
        self.experiment_groups : list[dict[str, str] | dict[str, list[str]]]
        self.learner : Reinforced_DNN
        self.hyper_dict : list[dict[str, Any]]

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

    def get_learner_object(self, batch_X) -> Self:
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
    
    def train(self) -> Self:
        unsaved_iters : list[dict[str, str]]

        for dataset_type in self.dataset_paths.keys():
            csv_paths : list[str] = self.dataset_paths[dataset_type].keys()

            for path in csv_paths:
                df : pd.DataFrame = pd.read_csv(self.dataset_paths[dataset_type][path])
                    
                X : list[int] = df.iloc[:, :-1].values  # Features (x1, x2, x3, x4, x5)
                y : list[int] = df.iloc[:, -1].values   # Label (binary: 0 or 1)

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                scaler : StandardScaler = StandardScaler()

                bX_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                batch_X = bX_train[0:0+32]

                
                self.get_learner_object(batch_X)

                for idx, perm in enumerate(self.hyper_dict):
                    for group in self.experiment_groups:
                        with tf.device('/gpu:0'):
                            #Write time functions here
                            res  = self.learner.initialize_train_model( bX_train, 
                                                               y_train, 
                                                               n_episodes= perm["episodes"], 
                                                               batch_size=perm["batch_size"], 
                                                               performance_threshold = perm["performance_threshold"], 
                                                               sim_measure = group["sim_measure"][0], 
                                                               drift_detector = group["drift_detector"][0], 
                                                               alpha = perm["alpha"],
                                                               wil_p_value = perm["wil_p_value"])
                            
                overall_dataframe : pd.DataFrame = self.process_results(res, 
                                                                        n_episodes= perm["episodes"], 
                                                                        batch_size=perm["batch_size"], 
                                                                        performance_threshold = perm["performance_threshold"], 
                                                                        sim_measure = group["sim_measure"][0], 
                                                                        drift_detector = group["drift_detector"][0], 
                                                                        alpha = perm["alpha"],
                                                                        wil_p_value = perm["will_p_value"])
                flag = self.store_dataframe(overall_dataframe, dataset_type, path)
                if flag == False:
                    unsaved_iters.append({dataset_type : path})


    def process_results(self, res : dict[str, str], **kwargs) -> pd.DataFrame:
        final_df : dict[str, str] = {} 
        for key, value in kwargs.items():
            final_df[key] = value

        for key, value in res:
            if key in final_df.keys():
                final_df["_"+key] = value
            else:
                final_df[key] = value

        return pd.DataFrame(final_df) 
    
    def store_dataframe(self, overall_dataframe, dataset_type, path):
        try:
            overall_dataframe.to_csv(os.path.join(DATASET_STORAGE_DIR, f"{dataset_type}",f"{path}.csv"))
            return True

        except Exception as e:
            print(f"DataFrame could not be saved : {e}")
            return False


    def train_model(self):
        builder = (self.get_data_paths()
                   .get_experiment_groups()
                   .construct_hyperparameter_dict()
                   .train())
        return builder



if __name__ == "__main__":
    pass
    trainer = QlearningTrainer()
    res = trainer.train_model()

    if res :
        print("training_successful")
    else:
        print("training_unsuccessful")
