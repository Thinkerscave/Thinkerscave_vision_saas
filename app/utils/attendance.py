import pandas as pd
import os
from datetime import datetime, date
from threading import Lock
from app import config

# In-memory set to keep track of names already logged today
_logged_today = set()

# Lock to prevent simultaneous file writes (optional)
_file_lock = Lock()

def ensure_csv():
    """Create the attendance CSV file with headers if missing or empty."""
    if not os.path.exists(config.ATTENDANCE_CSV) or os.path.getsize(config.ATTENDANCE_CSV) == 0:
        os.makedirs(os.path.dirname(config.ATTENDANCE_CSV), exist_ok=True)
        df = pd.DataFrame(columns=["Name", "Time", "Status"])
        df.to_csv(config.ATTENDANCE_CSV, index=False)

def load_logged_today():
    """Load names already logged today into _logged_today set."""
    ensure_csv()
    today_str = date.today().strftime("%Y-%m-%d")
    df = pd.read_csv(config.ATTENDANCE_CSV)
    # Filter rows logged today and add names to set
    for _, row in df.iterrows():
        if str(row["Time"]).startswith(today_str):
            _logged_today.add(row["Name"])

# Load logged today on startup
load_logged_today()

def log_attendance(name: str) -> bool:
    """
    Log attendance of a person once per day.
    
    Returns True if logged, False if skipped due to daily deduplication or 'Unknown' name.
    """
    if name == "Unknown":
        return False

    ensure_csv()
    today_str = date.today().strftime("%Y-%m-%d")

    # Check if already logged today
    if name in _logged_today:
        # Already logged today, skip
        return False

    now = datetime.now()
    new_row = {"Name": name, "Time": now.strftime("%Y-%m-%d %H:%M:%S"), "Status": "Present"}

    with _file_lock:
        df = pd.read_csv(config.ATTENDANCE_CSV)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(config.ATTENDANCE_CSV, index=False)

    # Add to in-memory set so no duplicates for today
    _logged_today.add(name)

    print(f"[INFO] Attendance logged for {name} at {now.strftime('%Y-%m-%d %H:%M:%S')}")
    return True

def get_attendance(limit: int = 100):
    """Return the last `limit` attendance entries."""
    ensure_csv()
    df = pd.read_csv(config.ATTENDANCE_CSV)
    return df.tail(limit)
