"""One SQLite database shared by all three LangGraph agents and the API."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
DB_PATH = Path(os.getenv('DATABASE_PATH', str(ROOT / 'backend' / 'kindred.db')))
if not DB_PATH.is_absolute():
    DB_PATH = ROOT / DB_PATH

@contextmanager
def db(write=False):
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    try:
        if write:
            con.execute('BEGIN IMMEDIATE')  # serialize inventory updates before reading
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.execute('PRAGMA journal_mode=WAL')
        con.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, organization TEXT NOT NULL, initials TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id INTEGER NOT NULL REFERENCES users(id),
            kind TEXT NOT NULL CHECK(kind IN ('donation','request')), title TEXT NOT NULL,
            description TEXT NOT NULL, category TEXT NOT NULL,
            quantity INTEGER NOT NULL CHECK(quantity>0), remaining INTEGER NOT NULL CHECK(remaining>=0),
            condition TEXT NOT NULL, location TEXT NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL,
            available_from TEXT NOT NULL, available_to TEXT NOT NULL, ram_gb INTEGER NOT NULL DEFAULT 0,
            transport INTEGER NOT NULL DEFAULT 0, max_distance REAL NOT NULL DEFAULT 30,
            photo TEXT NOT NULL DEFAULT '', embedding TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
        );
        CREATE TABLE IF NOT EXISTS proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, donation_id INTEGER NOT NULL REFERENCES listings(id),
            request_id INTEGER NOT NULL REFERENCES listings(id), quantity INTEGER NOT NULL CHECK(quantity>0),
            donor_accepted INTEGER NOT NULL DEFAULT 0, recipient_accepted INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending'
        );
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, proposal_id INTEGER UNIQUE NOT NULL REFERENCES proposals(id),
            donation_id INTEGER NOT NULL REFERENCES listings(id), request_id INTEGER NOT NULL REFERENCES listings(id),
            quantity INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'Confirmed',
            pickup_from TEXT NOT NULL, pickup_to TEXT NOT NULL, distance REAL NOT NULL,
            transport INTEGER NOT NULL DEFAULT 0, donor_confirmed INTEGER NOT NULL DEFAULT 1,
            recipient_confirmed INTEGER NOT NULL DEFAULT 1, prediction REAL NOT NULL,
            features TEXT NOT NULL, label INTEGER, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, completed_at TEXT, note TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id),
            title TEXT NOT NULL, body TEXT NOT NULL, read INTEGER NOT NULL DEFAULT 0,
            booking_id INTEGER REFERENCES bookings(id), created_at TEXT NOT NULL,
            dedupe_key TEXT UNIQUE
        );
        CREATE TABLE IF NOT EXISTS agent_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, agent TEXT NOT NULL, user_id INTEGER,
            trace TEXT NOT NULL, created_at TEXT NOT NULL
        );
        ''')
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_open_proposal ON proposals(donation_id,request_id) WHERE status='pending'")

        # Additive migrations preserve the existing local database.
        additions={
            'transport_responsibility':"TEXT NOT NULL DEFAULT 'unassigned'",
            'driver_name':"TEXT NOT NULL DEFAULT ''",'vehicle_type':"TEXT NOT NULL DEFAULT ''",
            'vehicle_capacity':"INTEGER NOT NULL DEFAULT 0",'transport_verified_by':"INTEGER",
            'risk_level':"TEXT NOT NULL DEFAULT 'unreviewed'",'risk_factors':"TEXT NOT NULL DEFAULT '[]'",
            'last_assessed_at':"TEXT",'last_features':"TEXT NOT NULL DEFAULT '[]'",
            'prediction_basis':"TEXT NOT NULL DEFAULT 'independent planning inputs'",
            'assessment_version':"INTEGER NOT NULL DEFAULT 1",'manual_review':"INTEGER NOT NULL DEFAULT 0",
        }
        columns={r['name'] for r in con.execute('PRAGMA table_info(bookings)')}
        for name,definition in additions.items():
            if name not in columns:con.execute(f'ALTER TABLE bookings ADD COLUMN {name} {definition}')
        con.executescript("""
        CREATE TABLE IF NOT EXISTS schedule_proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,booking_id INTEGER NOT NULL REFERENCES bookings(id),
            proposed_by INTEGER NOT NULL REFERENCES users(id),pickup_from TEXT NOT NULL,pickup_to TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',created_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS one_pending_schedule ON schedule_proposals(booking_id) WHERE status='pending';
        CREATE TABLE IF NOT EXISTS coordination_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,booking_id INTEGER NOT NULL REFERENCES bookings(id),
            actor_id INTEGER REFERENCES users(id),action TEXT NOT NULL,details TEXT NOT NULL,created_at TEXT NOT NULL
        );
        """)
