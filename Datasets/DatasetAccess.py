import yaml
import os
from pathlib import Path
from typing import Any

class DataAccess():
    def __init__(self):
        self.dataset_dirs = ["RealWorld", "Synthetic"]
    
    def create_dataset_yaml(self, dataset_dir: Path, dataset_file_path_yaml : Path):
        data_files: dict[str, dict[str, str]] = {}

        # Make sure dataset_dir exists
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            print(f"No dataset directory found at {dataset_dir}")
            return
        for d in os.listdir(dataset_dir):
            print(f"The dataset dir : {d}")

        for dir_name in os.listdir(dataset_dir):
            
            dir_path = dataset_dir / dir_name 
            sub_data_files : dict[str, str] = {}

            if dir_path.is_dir() and dir_name in self.dataset_dirs:
                for file_path in dir_path.iterdir():
                    if file_path.is_file():
                        # Use a key for the file (e.g., filename) and value = path as string
                        sub_data_files[file_path.name] = str(file_path.resolve())

            data_files[dir_name] = sub_data_files

        try:
            with open(dataset_file_path_yaml, "w") as file:
                yaml.safe_dump(data_files, file, default_flow_style=False, sort_keys=False)
        except Exception as e:
            print(f"Error in creating yaml file for datasets: {e}") 

    def get_dataset_list(self, dataset_file_path : Path) -> dict[str, dict[str, str]]:

        datasets : dict[str, dict[str, str]] = {}
        dataset_list : dict[str, dict[str, str]] = {} 

        with open(dataset_file_path, "r") as file:
            datasets = yaml.safe_load(file) or {}
            
        if datasets.keys():
            for data_catagory, data_path in datasets.items():
                if data_path != {}:
                    dataset_list[data_catagory] = data_path

            return dataset_list 
        else:
            print("There are no datasets to process.\n")
            return dataset_list



    def __get__(self, instance : Any, owner : type) -> dict[str, dict[str, str]]:
        
        dataset_file_path : Path = Path(os.path.join(os.getcwd())) /"Datasets"/"datasets.yaml"
        dataset_list : dict[str, dict[str, str]] = {}
        
        try:
            if dataset_file_path.is_file() and dataset_file_path.stat().st_size != 0:
                print(os.getcwd())
                dataset_list = self.get_dataset_list(dataset_file_path)

            else:
                self.create_dataset_yaml(Path(os.path.join(os.getcwd(),"./Datasets")), dataset_file_path)
                dataset_list = self.get_dataset_list(dataset_file_path)

        except Exception as e:
            print(f"Error in retrieving datasets : {e}")

        return dataset_list
        
