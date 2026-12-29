"""Apply the mode-aware PostgreSQL job metadata migration to an existing cluster."""

import os
from pathlib import Path

import psycopg2


def main() -> None:
    sql_path = Path(__file__).resolve().parents[2] / "docker" / "init-db" / "07-add-mode-jobs.sql"
    connection = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        user=os.environ.get("POSTGRES_USER", "video_classifier"),
        password=os.environ.get("POSTGRES_PASSWORD", "changeme123"),
        database=os.environ.get("POSTGRES_DB", "video_classifier"),
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(sql_path.read_text(encoding="utf-8"))
        connection.commit()
    finally:
        connection.close()
    print("Applied mode-aware job migration")


if __name__ == "__main__":
    main()
