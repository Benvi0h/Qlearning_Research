import json
import os
from collections.abc import Generator
from pathlib import Path
from dataclasses import dataclass

@dataclass 
class ExperimentRetrieverConfig():
    experiment_setup_path : Path 

class ExperimentRetriever(ExperimentRetrieverConfig):

    def get_experiment_setup_path(self) -> Path:
        return self.experiment_setup_path 

    def retriever_experiment_setup(self, stream : bool = True) -> Generator:

        path : Path = self.get_experiment_setup_path()
        with open(path, "r") as file:
            json.load(file)
