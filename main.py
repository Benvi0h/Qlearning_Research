import json
import traceback

from ExperimentStatusDB import ExperimentStatusDB
from ExperimentTrainer import QlearningTrainer
from ExperimentRetriever import ExperimentRetriever


from configs.config import settings
from pathlib import Path

class QlearningTrainExecutor():

    def load_experiments_into_db(
        self,
        retriever: ExperimentRetriever,
        status_db: ExperimentStatusDB
    ) -> None:

        cur = status_db.conn.cursor()
        count = 0

        for exp in retriever.retriever_experiment_setup():

            _ = cur.execute(
                """
                INSERT INTO experiments
                (dataset_type, dataset_path, dataset_name, hyperparameters, experiment_group)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    exp["dataset_type"],
                    exp["dataset_path"],
                    exp["dataset_name"],
                    json.dumps(exp["hyperparameters"]),
                    json.dumps(exp["experiment_group"])
                )
            )

            count += 1

            if count % 1000 == 0:
                status_db.conn.commit()
                print(f"Loaded {count} experiments...")

        status_db.conn.commit()

    def execute(self) -> None:
        trainer = QlearningTrainer()
        _ = trainer.config.builder

        status_db = ExperimentStatusDB(db_path=settings.experiments_db.db)
        status_db.reset_running() 

        retriever = ExperimentRetriever(experiment_setup_path = Path(settings.experiments_metadata_paths.exp_metadata))
        _ = self.load_experiments_into_db(retriever, status_db)

        while True:
            experiment = status_db.fetch_next()

            if experiment is None:
                print("No more experiments to run.")
                break

            exp_id: int = experiment["id"]
            
            exp_dict = dict(experiment)

            # decode JSON columns
            if isinstance(exp_dict.get("hyperparameters"), str):
                exp_dict["hyperparameters"] = json.loads(exp_dict["hyperparameters"])

            if isinstance(exp_dict.get("experiment_group"), str):
                exp_dict["experiment_group"] = json.loads(exp_dict["experiment_group"])

            try:

                print(f"Training experiment {exp_id}")

                res_path, q_res_path = trainer.train(
                    exp_meta=dict(experiment),
                    status_obj=status_db,
                    experiment_id = exp_id,
                )

                status_db.mark_completed(exp_id, result_path= str(res_path), q_table_res_path=q_res_path)

            except Exception as e:
                print(f"Experiment {exp_id} failed: {e}")
                traceback.print_exc()

                status_db.mark_failed(exp_id, str(e))

            print(status_db.progress())
        

if __name__ == "__main__":
    
    executor = QlearningTrainExecutor()
    res = executor.execute()
    
    
    if res :
        print("training_successful")
    else:
        print("training_unsuccessful")
