import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import scipy
from scipy.stats import wilcoxon, ttest_ind
import matplotlib.pyplot as plt
from scipy.stats import kstest

import keras
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.callbacks import EarlyStopping


import random
import warnings

warnings.filterwarnings("ignore")

class DNN_model(Model):
    def __init__(self, input_units : int, activation : str, input_dim, **kwargs):
        super().__init__(**kwargs)

        self.input_units_DNN = input_units
        self.activation_DNN = activation       
        self.input_dim_DNN = input_dim

        # self.dense1 = Dense(units = self.input_units_DNN, activation = self.activation_DNN, input_dim = self.input_dim_DNN)
        self.dense1 = Dense(units = self.input_units_DNN, activation=activation)        
        self.dense2 = Dense(units = self.input_units_DNN * 2, activation = self.activation_DNN)
        self.dense3 = Dense(units = self.input_units_DNN * 4, activation = self.activation_DNN)
        self.dense4 = Dense(units = self.input_units_DNN * 2, activation = self.activation_DNN)
        self.dense5 = Dense(units = self.input_units_DNN, activation = self.activation_DNN)
        
        # self.output_layer = Dense(units = 1, activation = self.activation_DNN)
        self.output_layer = Dense(units=1)

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_units": self.input_units_DNN,
            "activation": self.activation_DNN,
            "input_dim": self.input_dim_DNN,
        })
        return config

    def call(self,  x):
        x = self.dense1(x)
        x = self.dense2(x)
        x = self.dense3(x)
        x = self.dense4(x)
        x = self.dense5(x)
        
        x = self.output_layer(x)
        return x
    
# Custom callback to stop training at desired accuracy
# @tf.function(jit_compile = True)
class StopAtAccuracy(tf.keras.callbacks.Callback):
    def __init__(self, target, target_loss, patience = 5):
        super().__init__()
        self.target_accuracy = target
        self.target_loss = target_loss * 0.4
        self.patience = patience
        self.max_accuracy = 0
        self.epochs_since_improvement = 0
    
    def on_epoch_end(self, epoch, logs=None):
        current_accuracy = logs.get("accuracy") or logs.get("binary_accuracy")
        current_loss = logs.get("loss")

        # Safety check
        if current_accuracy is None or current_loss is None:
            return       

        # if current_accuracy is not None and current_loss is not None:
        # current_accuracy >= self.target_accuracy and
        if  current_loss < self.target_loss and current_accuracy >= self.target_accuracy:
            print(f"\nTarget accuracy ({self.target_accuracy:.2f}) and loss ({self.target_loss:.2f}) reached. Stopping training.")
            self.model.stop_training = True

        # if current_accuracy > self.max_accuracy:
        #     self.max_accuracy = current_accuracy
        #     self.epochs_since_improvement = 0
        # else:
        #     self.epochs_since_improvement += 1
            
        # if self.epochs_since_improvement == self.patience:
        #     print(f"\nNo improvement in accuracy for {self.patience} consecutive epochs. Stopping training.")
        #     self.model.stop_training = True
