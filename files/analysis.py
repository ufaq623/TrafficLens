"""analysis.py - turns raw records into traffic numbers (volume, busy hours, etc.)."""
import io
import datetime as dt
import pandas as pd

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def congestion_level(count, low, high):
    """Few vehicles = Low, some = Medium, many = High."""
    if count <= low:
        return "Low"
    if count <= high:
        return "Medium"
    return "High"


def hour_label(h):
    return f"{int(h):02d}:00 - {int(h) + 1:02d}:00"


def read_exif_time(image_bytes):
    """Try to read the 'photo taken' time from the image. Returns datetime or None."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(image_bytes))
        exif = img.getexif()
        value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if value:
            return dt.datetime.strptime(str(value), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def add_time_columns(images_df):
    df = images_df.copy()
    df["captured_at"] = pd.to_datetime(df["captured_at"])
    df["hour"] = df["captured_at"].dt.hour
    df["date"] = df["captured_at"].dt.date
    df["day_num"] = df["captured_at"].dt.dayofweek
    return df


def hourly_summary(df):
    """Total vehicles, number of photos and average per photo, for each hour 0-23."""
    g = df.groupby("hour").agg(total_vehicles=("total_vehicles", "sum"),
                               photos=("id", "count"),
                               avg_per_photo=("total_vehicles", "mean"))
    g = g.reindex(range(24), fill_value=0).reset_index()
    g["avg_per_photo"] = g["avg_per_photo"].round(1)
    return g


def busiest_hours(df, n=3):
    """Busy hour = hour with the highest AVERAGE vehicles per photo (fair even if photo counts differ)."""
    s = hourly_summary(df)
    s = s[s["photos"] > 0].sort_values("avg_per_photo", ascending=False).head(n).copy()
    s["time_slot"] = s["hour"].apply(hour_label)
    return s[["time_slot", "avg_per_photo", "total_vehicles", "photos"]]


def daily_summary(df):
    return df.groupby("date")["total_vehicles"].sum().reset_index()


def type_summary(vehicles_df):
    if vehicles_df.empty:
        return pd.Series(dtype=int)
    return vehicles_df["vehicle_type"].value_counts()


def heatmap_table(df):
    """Rows = Mon..Sun, columns = hours, values = average vehicles per photo."""
    t = df.pivot_table(index="day_num", columns="hour",
                       values="total_vehicles", aggfunc="mean")
    return t.reindex(index=range(7), columns=range(24))


def count_accuracy(df):
    """df needs columns: photo, real_count (counted by eye), detected (counted by the app).
    Returns (table, overall_accuracy_percent, average_error_in_vehicles)."""
    d = df.copy()
    d["error"] = d["detected"] - d["real_count"]

    def one(r):
        if r["real_count"] > 0:
            return round(max(0.0, 1 - abs(r["error"]) / r["real_count"]) * 100, 1)
        return 100.0 if r["detected"] == 0 else 0.0

    d["accuracy_%"] = d.apply(one, axis=1)
    total_real = d["real_count"].sum()
    overall = max(0.0, 1 - d["error"].abs().sum() / total_real) * 100 if total_real > 0 else 0.0
    return d, round(overall, 1), round(d["error"].abs().mean(), 1)
