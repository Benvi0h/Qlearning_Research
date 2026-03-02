import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon, ttest_ind
import matplotlib.pyplot as plt
from scipy.stats import kstest
from pathlib import Path

from Learner_models.QLearner import DNN_model, StopAtAccuracy

import keras
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.callbacks import EarlyStopping

from DriftDetector import DriftDetectorsClass
from SimilarityMeasures import SimilarityMeasuresClass
import random
import warnings


warnings.filterwarnings("ignore")


class Reinforced_DNN:
    def __init__(self,
                 state_space, 
                 action_space, 
                 input_dim = None, 
                 activation = "relu", 
                 input_units = 12,
                 learning_rate=0.1, 
                 discount_factor=0.9, 
                 exploration_rate=1.0, 
                 exploration_decay=0.995):

        self.sim = SimilarityMeasuresClass() 
        self.model = None
        self.input_units_DNN = input_units
        self.activation_DNN = activation
        self.input_dim_DNN = input_dim

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.q_table = np.zeros((state_space, action_space))

        self.final_performance = []
        self.initial_performance = []
        self.performance_improvement = []
        self.drift_points = []
        
        self.state_ref_data = {}
        self.state_ref_weights = {}
        self.number_of_actions = 0
        self.model_current_state = 0
        self.action_threshold = action_space

        self.display_loss = []
        self.dispaly_accuracy = []

    def create_new_action(self, data, target, target_state, model, previous_loss, target_accuracy = 0.80, init = 0):
            print(f"Model Compiled for new action")
            new_performance_loss = previous_loss + 0.1
            while new_performance_loss > previous_loss:
                if init == 0:
                    action_taken = random.choice(range(self.number_of_actions))
                # model.compile(
                #     optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                #     loss=keras.losses.BinaryCrossentropy(),
                #     metrics=[
                #         keras.metrics.BinaryAccuracy(),
                #         keras.metrics.FalseNegatives(),
                #         "accuracy"
                #     ],
                # )
                if init == 0:
                    model.load_weights(self.state_ref_weights[action_taken], skip_mismatch=True)
                print(f"Model Compiled...")
                target_accuracy = target_accuracy
                early_stopping = EarlyStopping(
                    monitor='accuracy',          # Monitor the training accuracy
                    patience=0,                  # Stop as soon as condition is met
                    mode='max',                  # Maximize accuracy
                    min_delta=0.001,             # Minimum change to qualify as improvement
                    restore_best_weights=True
                )
                stop_at_accuracy = StopAtAccuracy(target=target_accuracy, target_loss = previous_loss)
        
                print(f"Model Fitting...")
                print(f"Target loss {previous_loss}")
                model.fit(x= data, y = target, epochs = 100, verbose = 0, callbacks=[stop_at_accuracy])
                new_performance_loss = model.evaluate(data, target, verbose = 0)[0]
                if new_performance_loss > previous_loss:
                    print(f"Model training failed, new performance {new_performance_loss} is greater than the previous loss {previous_loss}")

            print(f"Model trained from scratch, new performance loss : {new_performance_loss}")
            
            if self.number_of_actions < self.action_threshold:
                action_taken = self.number_of_actions
                model.save_weights(f"Model_weights/model_action{action_taken}.weights.h5")
                self.state_ref_weights[action_taken] = f"Model_weights/model_action{action_taken}.weights.h5"
                print(f"Model weights for action {action_taken} has been saved at {self.state_ref_weights[action_taken]}")
                reward = previous_loss - new_performance_loss
                
                print(f"Model reward for new action {action_taken} : {reward}\n")
                # self.update_q_table(target_state, action_taken, reward, target_state)
                self.number_of_actions += 1
                
            else :   
                action_taken = self.number_of_actions + 1
                print("Action threshold reached... No new action can be added")
                
            print(f"Total number of actions : {self.number_of_actions}\n")   
            return model, action_taken, reward

    # @tf.function(jit_compile= True)
    def get_action(self, data, target, model, target_state, performance_threshold = 0.75):
        ## This function determines the action that the model must take to achive goo performance
        ## This takes the exploration and exploitation methods to determine its next actions
        # dup_model = model
        dup_model = tf.keras.models.clone_model(model)
        dup_model.set_weights(model.get_weights())

        action = 0 
        reward = 0
        action_taken = 0
        new_performance = 0
        print("Determining action ...")
        
        ## First check the models performanceabs
        current_performance_accuracy = round(model.evaluate(data, target, verbose = 0)[-1], 2)
        previous_loss = round(model.evaluate(data, target, verbose = 0)[0], 2)
        
        if current_performance_accuracy < performance_threshold:
            print(f"Model's current performance {current_performance_accuracy} was less than the threshold : {performance_threshold}")
            # Exploration
            if (random.uniform(0, 1) < self.exploration_rate and self.number_of_actions > 10):
                print("Exploration action taken, model training start...")
                action_taken = random.choice(range(self.number_of_actions))
                
                model.load_weights(self.state_ref_weights[action_taken], skip_mismatch=True)
                print(f"model weights {action_taken} were loaded")
                # model.fit(x= data, y = target, epochs = 10, verbose = 0)
                # print(f"model {model} was fit using weights {action_taken}\n")
                new_performance_loss = round(model.evaluate(data, target, verbose = 0)[0], 2)
                new_performance_accuracy = round(model.evaluate(data, target, verbose = 0)[-1], 2)
                
                reward = previous_loss - new_performance_loss
                
                if new_performance_loss <= previous_loss:
                    action = action_taken
                else:
                    action = action_taken
                    model = dup_model
                    
                print(f"Model's performance loss before weight fit {previous_loss} \nModel's performance loss after weight fit {new_performance_loss}")
                print(f"Model's performance accuracy before weight fit {current_performance_accuracy} \nModel's performance loss after weight fit {new_performance_accuracy}")
            
            else:       
                # Exploitation
                print("Exploitation action taken, model training start...")
                action_taken = np.argmax(self.q_table[target_state])
                
                model.load_weights(self.state_ref_weights[action_taken], skip_mismatch=True)
                print(f"model weights {action_taken} were loaded")
                print(f"model {model} was initialized using weights {action_taken}\n")
                    
                new_performance_loss = round(model.evaluate(data, target, verbose = 0)[0], 2)
                new_performance_accuracy = round(model.evaluate(data, target, verbose = 0)[-1], 2)
                
                reward =  previous_loss - new_performance_loss 
                
                if new_performance_loss < previous_loss:
                    action = action_taken  
                else:
                    print(f"New action created due to inadequate performance in exploit\n")
                    model_res, action_taken, reward_r = self.create_new_action(data, target, target_state, model, previous_loss, performance_threshold)
                    model = model_res
                    action = action_taken
                    reward = reward_r
                    new_performance_loss = round(model.evaluate(data, target, verbose = 0)[0], 2)
                    new_performance_accuracy = round(model.evaluate(data, target, verbose = 0)[-1], 2)
                    
                print(f"Model's performance loss before weight fit {previous_loss} \nModel's performance loss after weight fit {new_performance_loss}")
                print(f"Model's performance accuracy before weight fit {current_performance_accuracy} \nModel's performance loss after weight fit {new_performance_accuracy}")
                
        elif current_performance_accuracy >= performance_threshold:
            print(f"No significant change in performance accuracy, so no new action\n")
            action = 0 
            reward = 0 
            new_performance_loss = previous_loss
            print(f"Model's performance loss before weight fit {previous_loss} \nModel's performance loss after weight fit {new_performance_loss}")
            print(f"Model's performance accuracy before weight fit {current_performance_accuracy} \nModel's performance loss after weight fit {current_performance_accuracy}")

        print(f"\nAction determination done")    
        
        print(f"Action taken : {action} \nReward : {reward}\n")
        return action, reward, new_performance_loss, model
        
    
    def update_q_table(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state])
        self.q_table[state, action] += self.learning_rate * (reward + self.discount_factor * self.q_table[next_state, best_next_action] - self.q_table[state, action])
    
    def decay_exploration(self):
        self.exploration_rate *= self.exploration_decay

    def init_state(self, state, data):
        self.state_ref_data[state] = data
        return state
        
    def determine_state(self, current_data, wil_p_value = 0.5, sim_measure = "ttest", evaluation = 0):
        print(f"Number of states available {len(self.state_ref_data)}")
        state_iter = 0
        target = 10000
        max_state = 0
        similarity_score = []
        
        for state_iter, ref_data in enumerate(self.state_ref_data):
            
            # res = ttest_ind(a=current_data, b=self.state_ref_data[ref_data], equal_var=True)
            # similar_columns = list(res[1] <= np.full(res[1].shape, wil_p_value)).count(True)
            res = self.sim.get_similarity_measure(
                sim_measure,
                current_data,
                self.state_ref_data[ref_data],
                wil_p_value= 0.05    
            )
            similar_columns = res["similar_columns"] 

            if similar_columns > 2:
                if similar_columns > max_state:
                    target = state_iter
                    # similarity_score = res[1]
                    similarity_score = res.get("p_value", res.get("statistic"))
                    max_state = similar_columns
        if target != 10000:    
            print(f"The similarity score of target state {target} : {similarity_score}")
            
        elif target == 10000:
            if evaluation == 0:  
                print(f"No appropriate state found in the existing list, creating new state") 
                state_iter += 1
                target = self.init_state(state_iter, current_data)
                print(f"New state {target} created")
                print(f"Target state : {target}")
                # res = ttest_ind(a=current_data, b=self.state_ref_data[ref_data], equal_var=True)
                # similar_columns = list(res[1] > np.full(res[1].shape, 0.05)).count(True)

                res = self.sim.get_similarity_measure(
                    sim_measure,
                    current_data,
                    self.state_ref_data[ref_data],
                    wil_p_value= 0.05    
                )
                similar_columns = res["similar_columns"]   

                print(f"Number of similar columns {similar_columns}\n")
                
            if evaluation == 1:
                eval_will_p_value = wil_p_value
                print(f"Similar state not found, finding the next best option...")
                
                while(target == 10000):
                    max_state_columns = 0
                    eval_will_p_value -= 0.2 * eval_will_p_value
                    print(f"Search with p_value {eval_will_p_value}...")
                    for state_iter, ref_data in enumerate(self.state_ref_data):
                        # res = ttest_ind(a=current_data, b=self.state_ref_data[ref_data], equal_var=True)
                        # similar_columns = list(res[1] > np.full(res[1].shape, eval_will_p_value)).count(True)

                        res = self.sim.get_similarity_measure(
                            sim_measure,
                            current_data,
                            self.state_ref_data[ref_data],
                            wil_p_value= 0.05    
                        )
                        similar_columns = res["similar_columns"]
                        if similar_columns > 2:
                            if similar_columns > max_state_columns:
                                target = state_iter
                                # similarity_score = res[1]
                                similarity_score = res.get("p_value", res.get("statistic"))
                                max_state_columns = similar_columns
                    
                    if target == 10000:
                        print("Search failed, retrying...\n")
                if target == 10000:
                    print(f"\nNo state found, assigning random state")
                    target = random.choice(range(len(self.state_ref_data)))
                else:
                    print(f"The similarity score of target state {target} : {similarity_score}\n")            

        return target
    def get_similarity_score(self):
        pass

    def detect_drift(
        self,
        data,
        ref_data,
        drift_detector: str,
        alpha = 0.05,
        min_drifted_columns=1,
        **kwargs
    ):
        """
        Parameters
        ----------
        data : np.ndarray
            Current window
        ref_data : np.ndarray
            Reference window
        drift_detector : str
            One of ['ks', 'chi_square', 'mann_whitney', 'cusum', 'adf', 'dtw', 'frechet']
        kwargs : dict
            Extra params (thresholds, bins, etc.)

        Returns
        -------
        drift_flag : int (0 or 1)
        test_stat : dict
        """
        dd_obj = DriftDetectorsClass(alpha = alpha) 
        match drift_detector:

            case "ks":
                test_stat = dd_obj.ks_test(ref_data, data)

            case "chi_square":
                test_stat = dd_obj.chi_square(ref_data, data, **kwargs)

            case "mann_whitney":
                test_stat = dd_obj.man_whitney(ref_data, data)

            case "cusum":
                test_stat = dd_obj.cumsum_offline(ref_data, data, **kwargs)

            case "adf":
                series = np.concatenate([ref_data, data])
                test_stat = dd_obj.adf(series)

            case "dtw":
                test_stat = dd_obj.dtw(ref_data, data, **kwargs)

            case "frechet":
                test_stat = dd_obj.frechet(ref_data, data, **kwargs)

            case _:
                raise ValueError(f"Unknown drift detector: {drift_detector}")

        drift_info = test_stat["drift"]

        if isinstance(drift_info, np.ndarray):
            drift_count = np.sum(drift_info)
            drift_flag = 1 if drift_count >= min_drifted_columns else 0
            test_stat["drift_count"] = int(drift_count)
        else:
            drift_flag = 1 if drift_info else 0
            test_stat["drift_count"] = int(drift_flag)

        return drift_flag, test_stat

    def train_with_drift_detection(self, model, X_train, y_train, n_episodes = 1000, batch_size = 32, performance_threshold = 0.75, sim_measure = "ttest", drift_detector = 'ks', alpha = 0.05, wil_p_value = 0.05):
        prev_loss = 0
        for episode in range(n_episodes):
            pos = random.randint(0, len(X_train) - batch_size)
            batch_X = X_train[pos:pos+batch_size]
            batch_y = y_train[pos:pos+batch_size]
            
            results = self.model.evaluate(batch_X, batch_y, verbose=0)
            loss = results[0]
            acc  = results[1]
            if episode != 0:
                detect_drifted, detected_stat = self.detect_drift(data = batch_X, ref_data = prev_data_x, drift_detector = drift_detector, alpha = alpha)
                
                # target_state_eval = self.determine_state(batch_X, wil_p_value = wil_p_value, evaluation=1)
                
                # prev_loss = self.model.evaluate(prev_data_x, prev_data_y, verbose = 0)[0]
                current_model_loss = loss 
                
            if (episode == 0):
                
                print("Start Training ...")
                

                self.initial_performance.append(loss)
                # model(batch_X)
                self.model_current_state = self.init_state(0 , batch_X) #Model state initialization = 0
                print(f"Model initialized with state {self.model_current_state}")
                r_model, action, reward = self.create_new_action(batch_X, batch_y, 0, model, 1, performance_threshold, init = 1)
                print(f"Model created with action {action} with accuracy {acc}")
                self.model  = r_model
                prev_data_x = batch_X
                prev_data_y = batch_y
                prev_loss = loss
                self.final_performance.append(round(loss, 2))
                self.performance_improvement.append(reward)
                self.update_q_table(self.model_current_state, action, reward, self.model_current_state)
                
                
            elif (( detect_drifted == 1 or current_model_loss > prev_loss) and episode != 0):
                ## Determine the target state for the model to reach, if there is no state that
                ## currently does not accommodate the data, a new state will be created
                self.initial_performance.append(current_model_loss)
                if detect_drifted == 1:
                    # print(f"Drift_detected in episode {episode}")
                    # print(f"Statistic values : {detected_stat[0]}")
                    # print(f"Statistic p-values : {detected_stat[1]}\n")
                    print(f"Detector          : {detected_stat.get('detector')}")
                    print(f"Statistic values  : {detected_stat.get('statistic')}")
                    print(f"Statistic p-value : {detected_stat.get('p_value')}")
                    print(f"Drift count       : {detected_stat.get('drift_count')}\n")
                else:
                    print(f"Decline in model's performance in episode {episode}")
                    print(f"Current model loss {current_model_loss}")
                    print(f"Model loss previously {prev_loss}")
                    
                print("Determining State...")
                target_state = self.determine_state(batch_X, wil_p_value = wil_p_value, sim_measure = sim_measure)
                self.drift_points.append(episode)
                action, reward, performance,r_model = self.get_action(batch_X, batch_y, self.model, target_state, performance_threshold = performance_threshold)
                final_action = action
                self.model = r_model
                self.final_performance.append(performance)
                self.performance_improvement.append(reward)
                self.model_current_state = target_state
                prev_loss = loss
                self.update_q_table(self.model_current_state, action, reward, target_state)
                prev_data_x = batch_X
                prev_data_y = batch_y
                

            else:
                self.initial_performance.append(current_model_loss)
                print(f"No Drift_detected in episode {episode}")
                print(f"No change in model performance :")
                print(f"previous loss {prev_loss}")
                print(f"current loss {current_model_loss}\n")
                
                print("No action performed")
                self.final_performance.append(current_model_loss)
                self.performance_improvement.append(0)
                ## Updating to the model's current state as there is no state change detected (drift) in this case
                self.update_q_table(self.model_current_state, 0, 0, self.model_current_state)
                prev_data_x = batch_X
                prev_data_y = batch_y
                prev_loss = current_model_loss
            
            # Decay exploration
            self.decay_exploration()
            print(f"Episode {episode} done...\n")
            print("="*70,"\n")
        
        return self.initial_performance, self.final_performance, self.performance_improvement, self.drift_points, self.model   

    def plot_results(self, performance_data, drift_data, indicate_drift = 1):
        plt.plot(performance_data)
        if indicate_drift == 1:
            for point in drift_points:
                plt.axvline(x= point, color = "red", linestyle = "dotted")

    #Apply styling to the dataframe (Q-table)
    def highlight_max_and_threshold(row):
        max_value = row.max()  # Find the max value in the row
        styles = []
        for value in row:
            if value == max_value:
                styles.append('background-color: blue')  # Highlight max value
            elif value > 0.0:
                styles.append('background-color: green')  # Highlight values over threshold
            elif value < 0.0:
                styles.append('background-color: red')
            else:
                styles.append('')  # No styling for other cells          
        return styles
        
    def display_q_table(self):
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.max_rows", 100)
        
        df = pd.DataFrame(self.q_table[:,:self.number_of_actions])
        styled_df = df.head(len(self.state_ref_data)).style.apply(highlight_max_and_threshold, axis = 1)
        
        return styled_df
    
    def initialize_train_model(self, X_train, y_train, n_episodes = 1000, batch_size = 32, performance_threshold = 0.75,  wil_p_value = 0.05, sim_measure = "ttest",  drift_detector = 'ks', alpha = 0.05):
        
        if not os.path.isdir("Model_weights"): 
            weights_dir = Path("Model_weights")
            weights_dir.mkdir(exist_ok=True) 

        self.model = DNN_model(self.input_units_DNN, 
                                self.activation_DNN ,
                                self.input_dim_DNN )

        self.model(tf.zeros((1, self.input_dim_DNN)))
        self.model.compile(
            
                    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                    loss=keras.losses.BinaryCrossentropy(from_logits=True),
                    metrics=[
                        keras.metrics.BinaryAccuracy(),
                        keras.metrics.FalseNegatives(),
                        "accuracy"
                    ],
                )
        self.model.summary()
        print(n_episodes)
        initial_history, final_history, improvement_history, drift_points, model = self.train_with_drift_detection(self.model, 
                                                                    X_train, 
                                                                    y_train, 
                                                                    n_episodes = n_episodes, 
                                                                    batch_size = batch_size, 
                                                                    performance_threshold = performance_threshold,
                                                                    wil_p_value = wil_p_value,
                                                                    sim_measure = sim_measure, drift_detector = drift_detector, alpha = alpha)
        
        self.model = model
        return self.return_required_values() 

    def evaluate_model(self, X_test, y_test, batch_size = 32, n_episodes = 1000,  wil_p_value = 0.5, sim_measure = "ttest", verbose = 1):
        model = self.model
        pos = random.randint(0, len(X_test) - batch_size)
        batch_X = X_test[pos:pos+batch_size]
        batch_y = y_test[pos:pos+batch_size]
        acc_list = []
        loss_list = []
        for episode in range(n_episodes):
            
            target_state = self.determine_state(batch_X, wil_p_value = wil_p_value, sim_measure = sim_measure, evaluation = 1)
            action_taken = np.argmax(self.q_table[target_state])

            # self.model.compile(
            #         optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            #         loss=keras.losses.BinaryCrossentropy(),
            #         metrics=[
            #             keras.metrics.BinaryAccuracy(),
            #             keras.metrics.FalseNegatives(),
            #             "accuracy"
            #         ],
            # )
            self.model.load_weights(self.state_ref_weights[action_taken], skip_mismatch=True)
            model_accuracy = self.model.evaluate(batch_X, batch_y, verbose = 0)[-1]
            model_loss = self.model.evaluate(batch_X, batch_y, verbose = 0)[0]
            if (episode == 0):
                print("Starting Evaluation...")
                prev_model_accuracy = model_accuracy
                prev_model_loss = model_loss
                
            acc_list.append(model_accuracy)
            loss_list.append(model_loss)
            
        self.dispaly_accuracy = acc_list
        self.display_loss = loss_list
        print(f"Average loss of the model : {np.mean(model_loss)}")
        print(f"Standard deviation loss of the model : {np.std(model_loss)}")
        print(f"Maximum loss of the model : {np.max(model_loss)}")
        print(f"Minimum loss of the model : {np.min(model_loss)}\n")
        
        print(f"Average accuracy of the model : {np.mean(model_accuracy)}")
        print(f"Standard deviation accuracy of the model : {np.std(model_accuracy)}")
        print(f"Maximum accuracy of the model : {np.max(model_accuracy)}")
        print(f"Minimum accuracy of the model : {np.min(model_accuracy)}\n")

        fig, ax = plt.subplots(1, 2, figsize=(15, 5))
        ax[0].set_ylim(min(self.dispaly_accuracy), max(self.dispaly_accuracy))
        ax[0].plot(self.dispaly_accuracy, color = "red")
        ax[1].set_ylim(min(self.display_loss), max(self.display_loss))
        ax[1].plot(self.display_loss, color = "orange")

        plt.show()
        return None


    def return_required_values(self) -> dict[any, any]:
        return {
            "input_units_DNN": self.input_units_DNN,
            "activation_DNN": self.activation_DNN,
            "input_dim_DNN": self.input_dim_DNN,

            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "exploration_rate": self.exploration_rate,
            "exploration_decay": self.exploration_decay,

            "q_table": self.q_table.tolist(),

            "final_performance": self.final_performance,
            "initial_performance": self.initial_performance,
            "performance_improvement": self.performance_improvement,
            "drift_points": self.drift_points,

            "state_ref_data": self.state_ref_data,
            "state_ref_weights": self.state_ref_weights,

            "number_of_actions": self.number_of_actions,
            "model_current_state": self.model_current_state,
            "action_threshold": self.action_threshold,

            "display_loss": self.display_loss,
            "display_accuracy": self.dispaly_accuracy
        }
