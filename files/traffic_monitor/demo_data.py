"""demo_data.py - makes fake (but realistic) traffic records so you can test charts without photos."""
import datetime as dt
import numpy as np
import database as db
import analysis as an

# Average vehicles per photo at each hour (rush hours at 8-9 and 17-18)
HOURLY = {6: 4, 7: 9, 8: 18, 9: 14, 10: 9, 11: 8, 12: 10, 13: 9, 14: 8,
          15: 10, 16: 15, 17: 20, 18: 17, 19: 11, 20: 7, 21: 5, 22: 3}
TYPES = ["car", "motorcycle", "bus", "truck", "bicycle"]
PROBS = [0.55, 0.25, 0.07, 0.10, 0.03]


def generate(low, high, days=7, seed=42):
    rng = np.random.default_rng(seed)
    today = dt.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start = today - dt.timedelta(days=days - 1)

    for d in range(days):
        day = start + dt.timedelta(days=d)
        weekend = day.weekday() >= 5
        for hour, base in HOURLY.items():
            for snap in range(2):
                n = int(rng.poisson(base * (0.6 if weekend else 1.0)))
                kinds = rng.choice(TYPES, size=n, p=PROBS)
                vehicles = [{"type": str(k),
                             "confidence": round(float(rng.uniform(0.5, 0.95)), 2),
                             "bbox": None} for k in kinds]
                when = day.replace(hour=hour, minute=15 + 30 * snap)
                db.save_record(f"demo_{day:%Y%m%d}_{hour:02d}_{snap}.jpg", when,
                               vehicles, an.congestion_level(n, low, high))
