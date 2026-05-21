"""
Database Manager — SQLite Patient Records
==========================================
Stores patient predictions and health reports.
SQLite is built into Python — no install needed.
"""

import os, sys, sqlite3, json, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ✅ FIX 1: Use SAME DB path everywhere
DB_PATH = getattr(config, "DATABASE_PATH",
                  os.path.join(os.path.dirname(__file__), "health_records.db"))


def _conn():
    return sqlite3.connect(DB_PATH)


def initialize_db():
    """Create tables if they don't already exist."""
    conn = _conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS health_records (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name    TEXT    NOT NULL,
            session_date    TEXT    NOT NULL,
            symptoms        TEXT,
            predicted_disease TEXT,
            confidence      REAL    DEFAULT 0,
            risk_level      TEXT    DEFAULT 'Unknown',
            nutrition_plan  TEXT,
            emergency_flag  INTEGER DEFAULT 0,
            report_path     TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_record(patient_name: str, report: dict,
                risk_level: str = "Unknown",
                report_path: str = "") -> int:

    initialize_db()
    conn = _conn()
    cur  = conn.cursor()

    symptoms  = json.dumps(
        report.get("symptom_analysis", {}).get("symptoms", []))
    disease   = report.get("final_diagnosis", "Unknown")
    conf      = report.get("confidence", 0.0)
    nutrition = json.dumps(report.get("nutrition_plan", {}))
    emergency = 1 if report.get("emergency", {}).get("is_emergency", False) else 0
    date      = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute("""
        INSERT INTO health_records
        (patient_name, session_date, symptoms, predicted_disease,
         confidence, risk_level, nutrition_plan, emergency_flag, report_path)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (patient_name, date, symptoms, disease,
          conf, risk_level, nutrition, emergency, report_path))

    row_id = cur.lastrowid
    conn.commit()
    conn.close()
    return row_id


def get_patient_history(patient_name: str) -> list:
    initialize_db()
    conn = _conn()
    cur  = conn.cursor()

    cur.execute("""
        SELECT * FROM health_records
        WHERE patient_name LIKE ?
        ORDER BY session_date DESC
    """, (f"%{patient_name}%",))

    rows = cur.fetchall()
    conn.close()
    return rows


def get_all_records(limit: int = 50) -> list:
    initialize_db()
    conn = _conn()
    cur  = conn.cursor()

    cur.execute("""
        SELECT * FROM health_records
        ORDER BY session_date DESC
        LIMIT ?
    """, (limit,))

    rows = cur.fetchall()
    conn.close()
    return rows


def delete_record(record_id: int):
    """Delete a single record by id."""
    initialize_db()
    conn = _conn()

    # ✅ FIX 2: Ensure correct table name
    conn.execute("DELETE FROM health_records WHERE id = ?", (record_id,))

    conn.commit()
    conn.close()


def get_stats() -> dict:
    initialize_db()
    conn = _conn()
    cur  = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM health_records")
    total = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM health_records WHERE emergency_flag = 1")
    emergencies = cur.fetchone()[0]

    cur.execute("""
        SELECT predicted_disease, COUNT(*) as cnt
        FROM health_records
        GROUP BY predicted_disease
        ORDER BY cnt DESC
        LIMIT 5
    """)

    top_diseases = cur.fetchall()

    conn.close()
    return {
        "total_records":  total,
        "emergencies":    emergencies,
        "top_diseases":   top_diseases
    }


# Auto-init
initialize_db()