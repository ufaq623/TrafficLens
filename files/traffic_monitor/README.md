# Smart Traffic Monitoring & Vehicle Detection

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```
Models download automatically the first time (internet needed once).

## Features
- Photos of ANY angle: Auto mode tries a normal model and a drone model and keeps the better result
- Video: checks one frame every few seconds and saves them with time
- Vehicle records in SQLite (traffic.db), CSV download
- Traffic volume, busy hours, vehicle types, congestion level, daily trend, weekly heatmap
- Accuracy Test tab: compare app counts with your real counts
- Optional custom fine-tuned model (train_visdrone.py on Google Colab)

## Files
app.py, detector.py, database.py, analysis.py, demo_data.py, video_utils.py, train_visdrone.py
