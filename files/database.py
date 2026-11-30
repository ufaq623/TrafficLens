"""database.py - keeps all vehicle records in a small SQLite file (traffic.db)."""
import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic.db")


def _connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    with _connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            captured_at TEXT,
            total_vehicles INTEGER,
            congestion TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS vehicles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER,
            vehicle_type TEXT,
            confidence REAL,
            x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER)""")


def save_record(filename, captured_at, vehicles, congestion):
    """Save one image + all its vehicles. Returns the image id."""
    with _connect() as con:
        cur = con.execute(
            "INSERT INTO images (filename, captured_at, total_vehicles, congestion) "
            "VALUES (?,?,?,?)",
            (filename, captured_at.strftime("%Y-%m-%d %H:%M:%S"), len(vehicles), congestion))
        image_id = cur.lastrowid
        for v in vehicles:
            box = v.get("bbox") or (None, None, None, None)
            con.execute(
                "INSERT INTO vehicles (image_id, vehicle_type, confidence, x1,y1,x2,y2) "
                "VALUES (?,?,?,?,?,?,?)",
                (image_id, v["type"], v["confidence"], *box))
    return image_id


def load_images():
    with _connect() as con:
        return pd.read_sql_query("SELECT * FROM images ORDER BY captured_at", con)


def load_vehicles():
    with _connect() as con:
        return pd.read_sql_query("SELECT * FROM vehicles", con)


def clear_all():
    with _connect() as con:
        con.execute("DELETE FROM vehicles")
        con.execute("DELETE FROM images")
