import pandas as pd 
import tensorflow as tf
import pprint
from itertools import product
from typing import Self

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
tf.config.optimizer.set_jit(False)
    
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("float32")

from DNNClass import Reinforced_DNN 
from Datasets.DatasetAccess import DataAccess
from config import settings


class Config:
    datasets : DataAccess = DataAccess()

class QlearningTrainer():
    def __init__(self):
        self.config : Config = Config()
        self.dataset_paths : dict[str, dict[str, str]]  
        self.experiment_groups : list[dict[str, str] | dict[str, list[str]]]
        self.learner : Reinforced_DNN
        self.hyper_dict : list[dict[str, str]]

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

    def get_learner_object(self) -> Self:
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

        for dataset_type in self.dataset_paths.keys():
            csv_paths : list = self.dataset_paths[dataset_type].keys()
            for path in csv_paths:
                df : pd.DataFrame = pd.read_csv(self.dataset_paths[dataset_type][path])
                    
                X : list[int] = df.iloc[:, :-1].values  # Features (x1, x2, x3, x4, x5)
                y : list[int] = df.iloc[:, -1].values   # Label (binary: 0 or 1)

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                scaler : StandardScaler = StandardScaler()

                bX_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)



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
                                                               wil_p_value = perm["will_p_value"])
                            
                overall_dataframe : pd.DataFrame = self.process_results(res, 
                                                                        n_episodes= perm["episodes"], 
                                                                        batch_size=perm["batch_size"], 
                                                                        performance_threshold = perm["performance_threshold"], 
                                                                        sim_measure = group["sim_measure"][0], 
                                                                        drift_detector = group["drift_detector"][0], 
                                                                        alpha = perm["alpha"],
                                                                        wil_p_value = perm["will_p_value"])
                self.store_dataframe(overall_dataframe, dataset_type, path)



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
        pass


    def train(self):
        builder = (self.get_data_paths()
                   .get_experiment_groups()
                   .get_learner_object()
                   .construct_hyperparameter_dict()
                   .train())






#    df = pd.read_csv('../linear_sudden_rotation_noise_and_redunce.csv')
#
#
#    # Assuming the label is the last column and features are all others
#    X = df.iloc[:, :-1].values  # Features (x1, x2, x3, x4, x5)
#    y = df.iloc[:, -1].values   # Label (binary: 0 or 1)
#
#    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
#    scaler = StandardScaler()
#    bX_train = scaler.fit_transform(X_train)
#    # X_test = scaler.transform(X_test)
#    batch_X = bX_train[0:0+32]
#
#    obj = Reinforced_DNN(
#                        100,
#                        100,
#                        input_dim = batch_X.shape[1], 
#                        activation = "relu", 
#                        input_units = 12,
#                        learning_rate=0.001, 
#                        discount_factor=0.9, 
#                        exploration_rate=1.0, 
#                        exploration_decay=0.995)
#
#    # with tf.device('/gpu:0'):
#    #Write time functions here
#    mod, initial_history, final_history, improvement_history, drift_data  = obj.initialize_train_model( bX_train, 
#                                                                                                    y_train, 
#                                                                                                    n_episodes= 100, 
#                                                                                                    batch_size=32, 
#                                                                                                    performance_threshold = 0.80, 
#                                                                                                    sim_measure = "ttest", drift_detector = 'ks', alpha = 0.05,
#                                                                                                wil_p_value = 0.6)
## Initialize drift detector object
#drift_obj = DriftDetectorsClass(alpha=0.05)
#
## Final results storage
#final_results = []
#
#for ds_path in dataset_paths:
#    # Load dataset
#    df = pd.read_csv(ds_path)
#    
#    X = df.iloc[:, :-1].values
#    y = df.iloc[:, -1].values
#    
#    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#    
#    scaler = StandardScaler()
#    X_train_scaled = scaler.fit_transform(X_train)
#    X_test_scaled = scaler.transform(X_test)
#    
#    # Create a batch for initialization
#    batch_X = X_train_scaled[:32]
#    
#    # Initialize and train model
#    obj = Reinforced_DNN(
#        100,
#        100,
#        input_dim=batch_X.shape[1],
#        activation="relu",
#        input_units=12,
#        learning_rate=0.001,
#        discount_factor=0.9,
#        exploration_rate=1.0,
#        exploration_decay=0.995
#    )
#    
#    mod, initial_hist, final_hist, improvement_hist, drift_data = obj.initialize_train_model(
#        X_train_scaled,
#        y_train,
#        n_episodes=100,
#        batch_size=32,
#        performance_threshold=0.80,
#        sim_measure="ttest",   # placeholder, we will evaluate below
#        drift_detector="ks",
#        alpha=0.05,
#        wil_p_value=0.6
#    )
#    
#    # Evaluate each group
#    for group in experiment_groups:
#        for sim in group["sim_measure"]:
#            for detector in group["drift_detector"]:
#                
#                # Compute drift
#                drift_result = drift_obj.get_drift_detector(
#                    detector,
#                    ref=X_train_scaled.flatten(),
#                    cur=X_test_scaled.flatten()
#                )
#                
#                # Compute similarity
#                sim_result = obj.get_similarity_measure(
#                    sim,
#                    current_data=X_test_scaled.flatten(),
#                    ref_data=X_train_scaled.flatten(),
#                    wil_p_value=0.05
#                )
#                
#                # Evaluate model (can also customize episodes or metrics)
#                metrics = obj.evaluate_model(X_test_scaled, y_test, n_episodes=100, wil_p_value=0.05)
#                
#                final_results.append({
#                    "dataset": ds_path.split("/")[-1],
#                    "group": group["group"],
#                    "sim_measure": sim,
#                    "drift_detector": detector,
#                    "drift_detected": drift_result["drift"],
#                    "drift_stat": drift_result.get("statistic"),
#                    "drift_p": drift_result.get("p_value"),
#                    "sim_stat": sim_result.get("statistic"),
#                    "sim_p": sim_result.get("p_value"),
#                    **metrics  # unpack metrics like accuracy, f1, etc.
#                })
#
## Convert results to DataFrame
#results_df = pd.DataFrame(final_results)
#results_df.to_csv("multi_dataset_results.csv", index=False)
#print("All results saved to multi_dataset_results.csv")
