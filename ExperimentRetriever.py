import json
from collections.abc import Generator
from pathlib import Path
from dataclasses import dataclass
from typing import Any

@dataclass 
class ExperimentRetrieverConfig():
    experiment_setup_path : Path 

class ExperimentRetriever(ExperimentRetrieverConfig):

    def get_experiment_setup_path(self) -> Path:
        return self.experiment_setup_path 

    def retriever_experiment_setup(self) -> Generator[dict[str, Any], None, None]:

        path: Path = self.get_experiment_setup_path()

        with open(path, "r", encoding="utf-8") as file:

            for line in file:
                if line.strip():
                    yield json.loads(line)
