# Building Condition Dashboard

A web dashboard for the **Drone-Based Building Condition Surveillance System** (Capstone II).
You upload a drone image or video. The dashboard runs the project's ML command:

```bash
python predict.py --runs-dir runs/effnet <image>
```

It shows the console output live while the command runs. When it finishes, it turns the 8 task predictions into an inspection result.

## Setup (once)

1. For video uploads, make sure FFmpeg is installed on the system and added to the path:

2. Install Flask into the same virtual environment that already has TensorFlow, one level before this dashboard's directory:

```
Building_Stuctural_Damage_Assessment\
    .venv\
    data\
    runs\effnet\...
    predict.py
    ...
    dashboard\          <-- here
        app.py
        start_dashboard.bat
        ...
```

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run it

Double-click `dashboard\start_dashboard.bat`, or from the repo folder run:

```bash
.venv\Scripts\activate
python dashboard\app.py
```

Then open **http://127.0.0.1:5000** in your browser.

The status pill in the top-right corner should say **"AI model online · 8/8 tasks"**.
If it says **"Simulation mode"**, the dashboard couldn't find `predict.py` or the trained models, and the results it shows are made up. Check that the folder is in the right place.

## What's on each tab

| Tab | What it shows |
|---|---|
| **Inspect** | A banner with live totals (images inspected, high-priority findings, average confidence, model accuracy). Upload as many different images as you want (select several at once, or use **+** to add more), or a drone video. Press **Inspect images**: a scanning animation runs while `predict.py` works in the background. Every run adds to a comparison table of all buildings. Click a row (or use ← →) to open an image's full result: priority, confidence ring, and the 8 task predictions. You can export a PDF report, JSON or CSV. |
| **History** | Every inspection is saved in `dashboard/history.json`. You can search, filter by priority, reopen or delete entries. |
| **Model performance** | Accuracy and macro F1 for each task, read from `runs/effnet/results.json` (or `results.md`), plus each task's confusion matrix, training curves and report. |

The console output is hidden. If a run fails, the error and the last lines of output appear under **Technical details**, so you can still see what went wrong.

The logo (a drone scanning a building) is in `dashboard/logo/` as `logo.svg` and `logo.png` (512×512), for slides and reports.

## Notes

- **Videos** are split into frames with **ffmpeg** (the same tool the team used in Capstone I). By default it takes one frame every 2 seconds, up to 12 frames, and you can change both. If ffmpeg isn't on PATH, the dashboard only accepts images.
- **Inspection priority** is a simple rule applied on top of the model's outputs. It is not part of the model:
  - **High:** partial or full collapse, or heavy damage.
  - **Medium:** damaged, moderate damage, spalling, or a shear/combined damage type.
  - **Low:** none of the above.
- Each of the 8 tasks is a separate model, so their predictions can disagree with each other.
- Predictions below 60% confidence are highlighted. Tasks whose test accuracy is under 65% are marked "treat with caution".

## Options

```bash
python dashboard\app.py --runs-dir runs/effnet       # which trained models to use
python dashboard\app.py --port 8000                  # different port
python dashboard\app.py --python C:\path\python.exe  # Python that has TensorFlow
python dashboard\app.py --simulate                   # fake results, for UI testing only
python dashboard\app.py --host 0.0.0.0               # let other devices on the network open it
```

By default, the dashboard runs `predict.py` with the repo's `.venv` Python if it finds one, so TensorFlow works even if Flask is installed somewhere else.
