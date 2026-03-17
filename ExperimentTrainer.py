import pandas as pd 
import tensorflow as tf
from pathlib import Path
import os
from typing import Self, Any, TypeVar, cast, Callable 
import time
import numpy as np 
import numpy.typing as npt

from Dataclasses.DnnDataclassRegistry import DNNDataclassRegistry
from Dataclasses.ModelEnums import ModelEnums
from ExperimentBuilder import ExperimentBuilder 
from ExperimentStatusDB import ExperimentStatusDB

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
    
from DNNClass import Reinforced_DNN 
from Datasets.DatasetAccess import DataAccess
from configs.config import settings

from dataclasses import dataclass

T = TypeVar("T")
DATASET_STORAGE_DIR = "./Dataset_store/"
Q_TABLE_STORAGE_PATH = "./QTables"

class Config:
    datasets : DataAccess = DataAccess()
    builder : ExperimentBuilder = ExperimentBuilder() 

@dataclass
class SplitData:
    X_test: npt.NDArray[np.float64]
    y_train: npt.NDArray[np.float64]
    y_test: npt.NDArray[np.float64]
    X_train_scaled: npt.NDArray[np.float64]
    batch_X: npt.NDArray[np.float64]

    def __iter__(self):
        yield self.X_test
        yield self.y_train
        yield self.y_test
        yield self.X_train_scaled
        yield self.batch_X


class QlearningTrainer():
    def __init__(self):
        self.config : Config = Config()
        self.dataset_paths : dict[str, dict[str, str]]  
        self.experiment_groups : list[dict[str, str] | dict[str, list[str]]]
        self.learner : Reinforced_DNN
        self.hyper_dict : list[dict[str, Any]]

    def build_experiment_result(self,
            train_res,
            eval_res,
            perm: dict,
            group: dict,
            dataset_type: str,
            dataset_path: str,
            training_time,
            evalutation_time,
            overall_duration,
            activation,        
            input_units,       
            learning_rate,     
            discount_factor,   
            exploration_rate,  
            exploration_decay,) -> dict[str, T]:



        combined = {
            "dataset_type": dataset_type,
            "dataset_path": dataset_path,
            "input_units": input_units,
            "activation" : activation,        
            "learning_rate" : learning_rate,     
            "discount_factork" : discount_factor,   
            "exploration_rate" : exploration_rate,  
            "exploration_decay" : exploration_decay,    
            
            "n_episodes": perm["episodes"],
            "batch_size": perm["batch_size"],
            "performance_threshold": perm["performance_threshold"],
            "alpha": perm["alpha"],
            "wil_p_value": perm["wil_p_value"],
            "sim_measure": group["sim_measure"][0],
            "drift_detector": group["drift_detector"][0],

            "initial_performance": train_res.initial_performance,
            "final_performance": train_res.final_performance,
            "performance_improvement": train_res.performance_improvement,
            "drift_points": train_res.drift_points,
            "num_actions": train_res.number_of_actions,
            "num_states": train_res.number_of_states,

            "eval_mean_loss": eval_res.avg_loss,
            "eval_std_loss": eval_res.std_loss,
            "eval_mean_accuracy": eval_res.avg_acc,
            "eval_std_accuracy": eval_res.std_acc,

            "experiment_training_duration": training_time,
            "experiment_eval_duration": evalutation_time,
            "experiment_overall_duration": overall_duration,
        }

        return combined 
 
    def split_data(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
    ) -> SplitData:

        X_train, X_test, y_train, y_test = cast(
            tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ],
            cast(object, train_test_split(X, y, test_size=0.2, random_state=42)),
        )

        scaler: StandardScaler = StandardScaler()

        # store result first
        transform = cast(
            Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
            scaler.transform,
        )

        fit_transform = cast(
            Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
            scaler.fit_transform,
        )

        bX_train: npt.NDArray[np.float64] = fit_transform(X_train)
        X_test_scaled: npt.NDArray[np.float64] = transform(X_test)

        batch_X: npt.NDArray[np.float64] = bX_train[0:32]

        return SplitData(
            X_test_scaled,
            y_train,
            y_test,
            bX_train,
            batch_X,
        )

    def train(self, exp_meta: dict[str, object], status_obj : ExperimentStatusDB, experiment_id : int) -> str:

        # Enable GPU memory growth
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        dataset_type: str = cast(str, exp_meta["dataset_type"])
        path: str = cast(str, exp_meta["dataset_path"])
        dataset_name : str = cast(str, exp_meta["dataset_name"]) 

        group: dict[str, object] = cast(dict[str, object], exp_meta["experiment_group"])
        perm: dict[str, float | int] = cast(dict[str, float | int], exp_meta["hyperparameters"])

        sim_measures: list[str] = cast(list[str], group["sim_measure"])
        drift_detectors: list[str] = cast(list[str], group["drift_detector"])

        # Load dataset
        read_csv = cast(Callable[[str | Path], pd.DataFrame], pd.read_csv,)
        df: pd.DataFrame = read_csv(Path(path))
        
        
        X: npt.NDArray[np.float64] = cast(
            npt.NDArray[np.float64],
            df.iloc[:, :-1].to_numpy(dtype=np.float64),
        )

        y: npt.NDArray[np.float64] = cast(
            npt.NDArray[np.float64],
            df.iloc[:, -1].to_numpy(dtype=np.float64),
        )
        # Split + scale
        X_test, y_train, y_test, bX_train, batch_X = self.split_data(X=X, y=y)


        with Reinforced_DNN(
            settings.DNN_Model_config.state_space,
            settings.DNN_Model_config.action_space,
            input_dim=batch_X.shape[1],
            activation=settings.DNN_Model_config.activation,
            input_units=settings.DNN_Model_config.input_units,
            learning_rate=settings.DNN_Model_config.learning_rate,
            discount_factor=settings.DNN_Model_config.discount_factor,
            exploration_rate=settings.DNN_Model_config.exploration_rate,
            exploration_decay=settings.DNN_Model_config.exploration_decay,
        ) as learner:

            device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
            with tf.device(device):

                for drift_detector in drift_detectors:
                    for sim_measure in sim_measures:

                        start_time_overall_time = time.time()

                        train_config = DNNDataclassRegistry.get(ModelEnums.TRAINING_CONFIG)(
                            n_episodes=perm["episodes"],
                            batch_size=perm["batch_size"],
                            performance_threshold=perm["performance_threshold"],
                            sim_measure=sim_measure,
                            drift_detector=drift_detector,
                            alpha=perm["alpha"],
                            wil_p_value=perm["wil_p_value"],
                        )

                        start_train_time = time.perf_counter()
                        train_res = learner.initialize_train_model(
                            bX_train,
                            y_train,
                            train_config,
                        )
                        end_train_time = time.perf_counter()
                        training_time = end_train_time - start_train_time

                        q_table_res_path : str = self.store_q_table(
                            q_table = train_res.q_table,
                            experiment_id = experiment_id, 
                            dataset_type = dataset_type)


                        eval_config = DNNDataclassRegistry.get(ModelEnums.EVAL_CONFIG)(
                            batch_size=perm["batch_size"],
                            n_episodes=perm["episodes"],
                            wil_p_value=perm["wil_p_value"],
                            sim_measure=sim_measure,
                            verbose = 1,
                        )

                        start_eval_time = time.perf_counter()
                        eval_res = learner.evaluate_model(
                            X_test,
                            y_test,
                            eval_config,
                        )
                        end_eval_time = time.perf_counter()
                        evalutation_time = end_eval_time - start_eval_time

                        end_time_overall_time = time.perf_counter()
                        overall_duration = end_time_overall_time - start_time_overall_time 

                        combined_result = self.build_experiment_result(
                            train_res,
                            eval_res,
                            perm,
                            group,
                            dataset_type,
                            path,
                            training_time,
                            evalutation_time,
                            overall_duration,
                            settings.DNN_Model_config.activation,
                            settings.DNN_Model_config.input_units,
                            settings.DNN_Model_config.learning_rate,
                            settings.DNN_Model_config.discount_factor,
                            settings.DNN_Model_config.exploration_rate,
                            settings.DNN_Model_config.exploration_decay,
                        )

                        overall_dataframe = self.process_results(combined_result)

                        res_file_path : str = self.store_dataframe(
                            overall_dataframe,
                            dataset_type,
                            dataset_name,
                        )

                        
        return  res_file_path, q_table_res_path

    def process_results(self, combined_result: dict[T, T]) -> pd.DataFrame:
        df : pd.DataFrame = pd.DataFrame(data = [combined_result])
        return df    

    def store_q_table(self, q_table, experiment_id: int, dataset_type: str) -> str:
        try:
            qtable_dir = Path(Q_TABLE_STORAGE_PATH) / dataset_type
            qtable_dir.mkdir(parents=True, exist_ok=True)

            file_path = qtable_dir / f"q_table_exp_{experiment_id}.npy"

            np.save(file_path, q_table)

            print(f"Q-table saved to: {file_path}")

            return str(file_path)

        except Exception as e:
            print(f"Failed to save Q-table: {e}")
            return ""

    def store_dataframe(self, overall_dataframe : pd.DataFrame, dataset_type : str , path : str) -> str:
        try:
            res_dir : Path = Path(DATASET_STORAGE_DIR) / dataset_type
            res_dir.mkdir(parents=True, exist_ok=True)
            
            file_path : Path = Path(os.path.join(DATASET_STORAGE_DIR, f"{dataset_type}",f"{path}.csv"),)

            overall_dataframe.to_csv(
                        file_path,
                        mode="a",                 
                        header=not file_path.exists(),  
                        index=False)

            print(f"Dataframe has been saved to : {os.path.join(DATASET_STORAGE_DIR, f"{dataset_type}",f"{path}.csv")}")
            return str(file_path)

        except Exception as e:
            print(f"DataFrame could not be saved : {e}")
            return "None"


    
