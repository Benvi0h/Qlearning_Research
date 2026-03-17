import sqlite3
import json
from dataclasses import dataclass, field

@dataclass
class ExperimentStatusDB:
    db_path: str
    max_retries: int = 3

    conn: sqlite3.Connection = field(init=False)

    def __post_init__(self) -> None:
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    # -------------------------------
    # Database initialization
    # -------------------------------

    def _init_db(self) -> None:

        cur = self.conn.cursor()

        _ = cur.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            dataset_type TEXT,
            dataset_path TEXT,
            dataset_name TEXT,
            hyperparameters TEXT,
            experiment_group TEXT,

            status TEXT DEFAULT 'pending',
            retries INTEGER DEFAULT 0,

            res_result_path TEXT,
            q_table_result_path TEXT,
            error TEXT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)

        _ = cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_status ON experiments(status)"
        )

        self.conn.commit()

    # -------------------------------
    # Insert experiments
    # -------------------------------

    def insert_experiment(
        self,
        dataset_type: str,
        dataset_path: str,
        dataset_name : str,
        hyperparameters: dict[str, str|int|float],
        experiment_group: dict[str, str|int|float|list[str]]
    ) -> None:

        cur = self.conn.cursor()

        _ = cur.execute(
            """
            INSERT INTO experiments (
                dataset_type,
                dataset_path,
                dataset_name,
                hyperparameters,
                experiment_group
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                dataset_type,
                dataset_path,
                dataset_name,
                json.dumps(hyperparameters),
                json.dumps(experiment_group)
            )
        )

        self.conn.commit()

    # -------------------------------
    # Fetch next pending experiment
    # -------------------------------

    def fetch_next(self) -> dict[str , ...] | None:

        cur = self.conn.cursor()

        cur.execute(
            """
            UPDATE experiments
            SET status='running'
            WHERE id = (
                SELECT id
                FROM experiments
                WHERE status='pending'
                ORDER BY id
                LIMIT 1
            )
            RETURNING *
            """
        )

        row = cur.fetchone()

        self.conn.commit()

        if row is None:
            return None

        exp = dict(row)

        # decode JSON fields
        exp["hyperparameters"] = json.loads(exp["hyperparameters"])
        exp["experiment_group"] = json.loads(exp["experiment_group"])

        return exp

    # -------------------------------
    # Mark experiment completed
    # -------------------------------

    def mark_completed(self, exp_id: int, result_path: str, q_table_res_path : str) -> None:

        cur = self.conn.cursor()

        _ = cur.execute(
            """
            UPDATE experiments
            SET status='completed',
                res_result_path=?,
                q_table_result_path=?
            WHERE id=?
            """,
            (result_path, q_table_res_path, exp_id)
        )

        self.conn.commit()

    # -------------------------------
    # Mark experiment failed
    # -------------------------------

    def mark_failed(self, exp_id: int, error: str) -> None:

        cur = self.conn.cursor()

        _ = cur.execute(
            "SELECT retries FROM experiments WHERE id=?",
            (exp_id,)
        )

        retries = cur.fetchone()["retries"] + 1

        if retries >= self.max_retries:

            _ = cur.execute(
                """
                UPDATE experiments
                SET status='failed',
                    retries=?,
                    error=?
                WHERE id=?
                """,
                (retries, error, exp_id)
            )

        else:

            _ = cur.execute(
                """
                UPDATE experiments
                SET status='pending',
                    retries=?,
                    error=?
                WHERE id=?
                """,
                (retries, error, exp_id)
            )

        self.conn.commit()

    # -------------------------------
    # Reset jobs after crash
    # -------------------------------

    def reset_running(self) -> None:

        cur = self.conn.cursor()

        _ = cur.execute(
            """
            UPDATE experiments
            SET status='pending'
            WHERE status='running'
            """
        )

        self.conn.commit()

    # -------------------------------
    # Progress dashboard
    # -------------------------------

    def progress(self) -> dict[str, int]:

        cur = self.conn.cursor()

        _ = cur.execute(
            """
            SELECT status, COUNT(*) as count
            FROM experiments
            GROUP BY status
            """
        )

        rows = cur.fetchall()

        stats: dict[str, int] = {}

        for r in rows:
            stats[r["status"]] = r["count"]

        _ = stats.setdefault("pending", 0)
        _ = stats.setdefault("running", 0)
        _ = stats.setdefault("completed", 0)
        _ = stats.setdefault("failed", 0)

        stats["total"] = sum(stats.values())

        return stats       
