import pandas as pd 
import numpy as np
import tensorflow as tf


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
tf.config.optimizer.set_jit(False)
    
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("float32")

print(tf.__version__)
print(tf.config.list_physical_devices("GPU"))


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Assume your Reinforced_DNN class is already imported --- #
# --- Assume your DriftDetectorsClass and similarity measures are imported --- #

# Define datasets
dataset_paths = [
    "../linear_sudden_rotation_noise_and_redund.csv",
    "../dataset2.csv",
    "../dataset3.csv"
]

# Define G1-G5 mapping
experiment_groups = [
    {"group": "G1", "sim_measure": ["ttest"], "drift_detector": ["ks"]},
    {"group": "G2", "sim_measure": ["mann_whitney"], "drift_detector": ["mann_whitney"]},
    {"group": "G3", "sim_measure": ["jarque_bera"], "drift_detector": ["chi_square"]},
    {"group": "G4", "sim_measure": ["cosine", "pearson"], "drift_detector": ["dtw", "frechet"]},
    {"group": "G5", "sim_measure": ["energy"], "drift_detector": ["cusum", "adf"]}
]

# Initialize drift detector object
drift_obj = DriftDetectorsClass(alpha=0.05)

# Final results storage
final_results = []

for ds_path in dataset_paths:
    # Load dataset
    df = pd.read_csv(ds_path)
    
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create a batch for initialization
    batch_X = X_train_scaled[:32]
    
    # Initialize and train model
    obj = Reinforced_DNN(
        100,
        100,
        input_dim=batch_X.shape[1],
        activation="relu",
        input_units=12,
        learning_rate=0.001,
        discount_factor=0.9,
        exploration_rate=1.0,
        exploration_decay=0.995
    )
    
    mod, initial_hist, final_hist, improvement_hist, drift_data = obj.initialize_train_model(
        X_train_scaled,
        y_train,
        n_episodes=100,
        batch_size=32,
        performance_threshold=0.80,
        sim_measure="ttest",   # placeholder, we will evaluate below
        drift_detector="ks",
        alpha=0.05,
        wil_p_value=0.6
    )
    
    # Evaluate each group
    for group in experiment_groups:
        for sim in group["sim_measure"]:
            for detector in group["drift_detector"]:
                
                # Compute drift
                drift_result = drift_obj.get_drift_detector(
                    detector,
                    ref=X_train_scaled.flatten(),
                    cur=X_test_scaled.flatten()
                )
                
                # Compute similarity
                sim_result = obj.get_similarity_measure(
                    sim,
                    current_data=X_test_scaled.flatten(),
                    ref_data=X_train_scaled.flatten(),
                    wil_p_value=0.05
                )
                
                # Evaluate model (can also customize episodes or metrics)
                metrics = obj.evaluate_model(X_test_scaled, y_test, n_episodes=100, wil_p_value=0.05)
                
                final_results.append({
                    "dataset": ds_path.split("/")[-1],
                    "group": group["group"],
                    "sim_measure": sim,
                    "drift_detector": detector,
                    "drift_detected": drift_result["drift"],
                    "drift_stat": drift_result.get("statistic"),
                    "drift_p": drift_result.get("p_value"),
                    "sim_stat": sim_result.get("statistic"),
                    "sim_p": sim_result.get("p_value"),
                    **metrics  # unpack metrics like accuracy, f1, etc.
                })

# Convert results to DataFrame
results_df = pd.DataFrame(final_results)
results_df.to_csv("multi_dataset_results.csv", index=False)
print("All results saved to multi_dataset_results.csv")
