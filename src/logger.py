"""
logger.py
---------
Utility for saving chat logs in JSON format.
"""

import json
import os
from datetime import datetime

def log_interaction(mode, user_input, response):
    date = datetime.now().strftime("%Y-%m-%d")
    file_path = f"logs/session_{date}_{mode.lower()}_mode.json"

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "user_input": user_input,
        "model_response": response
    }

    os.makedirs("logs", exist_ok=True)
    if os.path.exists(file_path):
        with open(file_path, "r+", encoding="utf-8") as f:
            data = json.load(f)
            data.append(entry)
            f.seek(0)
            json.dump(data, f, indent=2)
    else:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump([entry], f, indent=2)
