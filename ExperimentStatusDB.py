import sqlite3
from configs.config import settings
from dataclasses import dataclass, field
from typing import cast

class ExpemimentStatusDB(ExpemimentConfig):
    conn : sqlite3.Connection 
    cur : sqlite3.Cursor 
    db : str = settings.experiments_db.db
    
    def init_db(self):
        self.conn = sqlite3.connect(self.db)
        self.cur = self.conn.cursor()

        _ = self.cur.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_type TEXT,
            dataset_path TEXT,
            hyperparameters TEXT,
            experiment_group TEXT,

            status TEXT DEFAULT 'pending',
            retries INTEGER DEFAULT 0,
            max_retries INTEGER DEFAULT 3,

            result_path TEXT,
            error TEXT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)

        self.cur.execute("CREATE INDEX IF NOT EXISTS idx_status ON experiments(status)")

        self.conn.commit()
    
    def close_conn(self):
        self.conn.close()

    def fetch_job(self):
        cur = self.conn.cursor()

        cur.execute("""
            SELECT id, dataset_type, dataset_path,
                hyperparameters, experiment_group
            FROM experiments
            WHERE status='pending'
            LIMIT 1
        """)

        job = cur.fetchone()

        if job is None:
            return None

        job_id = job[0]

        _ = cur.execute(
            "UPDATE experiments SET status='running' WHERE id=?",
            (job_id,)
        )

        self.conn.commit()
        return job
