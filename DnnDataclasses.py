from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
from random import random
from DNNClass import Reinforced_DNN

from collections.abc import Sequence
from typing import Any


@dataclass(frozen=True, slots=True)
class EvalResults:
    avg_loss: float
    std_loss: float
    max_loss: float
    min_loss: float
    avg_acc: float
    std_acc: float
    max_acc: float
    min_acc: float

    @classmethod
    def from_metrics(
        cls,
        loss_values: Sequence[float],
        acc_values: Sequence[float],
    ) -> "EvalResults":
        """
        Create EvalResults from raw metric lists.
        """

        if not loss_values:
            raise ValueError("loss_values cannot be empty")

        if not acc_values:
            raise ValueError("acc_values cannot be empty")

        loss_array = np.asarray(loss_values, dtype=np.float64)
        acc_array = np.asarray(acc_values, dtype=np.float64)

        return cls(
            avg_loss=float(np.mean(loss_array)),
            std_loss=float(np.std(loss_array)),
            max_loss=float(np.max(loss_array)),
            min_loss=float(np.min(loss_array)),
            avg_acc=float(np.mean(acc_array)),
            std_acc=float(np.std(acc_array)),
            max_acc=float(np.max(acc_array)),
            min_acc=float(np.min(acc_array)),
        )
               

@dataclass(slots=True)
class EvaluationConfig:
    batch_size: int = 32
    n_episodes: int = 1000
    wil_p_value: float = 0.5
    sim_measure: str = "ttest"
    verbose: int = 1
    seed: int | None = None

    def validate(self, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Validate evaluation parameters and dataset consistency."""

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        if self.n_episodes <= 0:
            raise ValueError("n_episodes must be > 0")

        if len(X_test) != len(y_test):
            raise ValueError("X_test and y_test must have the same length")

        if len(X_test) < self.batch_size:
            raise ValueError("batch_size cannot exceed dataset size")

    def set_seed(self) -> None:
        """Set reproducibility seed if provided."""
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)


@dataclass(slots=True)
class ModelValidation:
    q_table: np.ndarray
    state_ref_weights: list

    def validate(self) -> None:
        if self.q_table is None:
            raise ValueError("q_table is None")

        if self.state_ref_weights is None:
            raise ValueError("state_ref_weights is None")

        if len(self.state_ref_weights) == 0:
            raise ValueError("state_ref_weights is empty")




@dataclass(slots=True)
class TrainingConfig:
    n_episodes: int = 1000
    batch_size: int = 32
    performance_threshold: float = 0.75
    wil_p_value: float = 0.05
    sim_measure: Literal["ttest", "ks"] = "ttest"
    drift_detector: Literal["ks", "adwin", "page_hinkley"] = "ks"
    alpha: float = 0.05

    def validate(self, X_train: np.ndarray, y_train: np.ndarray) -> None:

        if self.n_episodes <= 0:
            raise ValueError("n_episodes must be > 0")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        if not (0.0 < self.performance_threshold <= 1.0):
            raise ValueError("performance_threshold must be in (0, 1]")

        if not (0.0 < self.wil_p_value <= 1.0):
            raise ValueError("wil_p_value must be in (0, 1]")

        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")

        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have same length")

        if len(X_train) < self.batch_size:
            raise ValueError("batch_size cannot exceed dataset size")


@dataclass(frozen=True, slots=True)
class TrainingResults:
    # --- Model architecture ---
    input_units_DNN: int
    activation_DNN: str
    input_dim_DNN: int

    # --- RL hyperparameters ---
    learning_rate: float
    discount_factor: float
    exploration_rate: float
    exploration_decay: float

    # --- Q-learning state ---
    q_table: list[list[float]]
    number_of_actions: int
    model_current_state: int
    action_threshold: float

    # --- Performance ---
    initial_performance: Optional[float]
    final_performance: Optional[float]
    performance_improvement: Optional[float]

    # --- Drift ---
    drift_points: list[int]

    # --- State references ---
    state_ref_data: Any
    state_ref_weights: list[str]

    # --- Evaluation history ---
    display_loss: list[float]
    display_accuracy: list[float]

    @classmethod
    def from_trainer(cls, trainer: Reinforced_DNN) -> "TrainingResults":
        """
        Build TrainingResults safely from trainer instance.
        """

        return cls(
            input_units_DNN=trainer.input_units_DNN,
            activation_DNN=trainer.activation_DNN,
            input_dim_DNN=trainer.input_dim_DNN,

            learning_rate=trainer.learning_rate,
            discount_factor=trainer.discount_factor,
            exploration_rate=trainer.exploration_rate,
            exploration_decay=trainer.exploration_decay,

            q_table=trainer.q_table.tolist()
                if isinstance(trainer.q_table, np.ndarray)
                else trainer.q_table,

            number_of_actions=trainer.number_of_actions,
            model_current_state=trainer.model_current_state,
            action_threshold=trainer.action_threshold,

            initial_performance=trainer.initial_performance,
            final_performance=trainer.final_performance,
            performance_improvement=trainer.performance_improvement,

            drift_points=trainer.drift_points,

            state_ref_data=trainer.state_ref_data,
            state_ref_weights=trainer.state_ref_weights,

            display_loss=trainer.display_loss,
            display_accuracy=trainer.dispaly_accuracy,
        ) 
