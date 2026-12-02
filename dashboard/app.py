"""
Building Condition Dashboard
============================
A web dashboard for the Drone-Based Building Condition Surveillance System.

It runs the project's ML command:

    python predict.py --runs-dir runs/effnet <image>

streams the console output to the browser while it runs, parses the
8 task predictions, and shows them as an inspection result.

Put this "dashboard" folder inside the repo folder
(-Classification-of-Images-for-Building-Damage-Assessment), next to predict.py,
then run:

    python dashboard/app.py

and open http://127.0.0.1:5000
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime

from flask import (Flask, Response, abort, jsonify, request,
                   send_from_directory, stream_with_context)
from werkzeug.utils import secure_filename

HERE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(HERE, "uploads")
HISTORY_FILE = os.path.join(HERE, "history.json")
MOCK_SCRIPT = os.path.join(HERE, "mock_predict.py")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

# The 8 tasks, in the same order and with the same class names as config.py.
TASKS = [
    {"number": 1, "key": "scene_level", "title": "Scene level", "classes": ["Pixel", "Object", "Structure"]},
    {"number": 2, "key": "damage_state", "title": "Damage state", "classes": ["Damaged", "Undamaged"]},
    {"number": 3, "key": "spalling", "title": "Spalling condition", "classes": ["Spalling", "Non-spalling"]},
    {"number": 4, "key": "material", "title": "Material type", "classes": ["Steel", "Other"]},
    {"number": 5, "key": "collapse_mode", "title": "Collapse mode", "classes": ["Non-collapse", "Partial collapse", "Full collapse"]},
    {"number": 6, "key": "component_type", "title": "Component type", "classes": ["Beam", "Column", "Wall", "Other"]},
    {"number": 7, "key": "damage_level", "title": "Damage level", "classes": ["No damage", "Minor", "Moderate", "Heavy"]},
    {"number": 8, "key": "damage_type", "title": "Damage type", "classes": ["No damage", "Flexural", "Shear", "Combined"]},
]
TASK_BY_TITLE = {t["title"]: t for t in TASKS}

# Results from runs/effnet/results.md in the ML Model Demo, used only if the
# results.json / results.md files can't be found on disk.
FALLBACK_METRICS = [
    {"task": 1, "title": "Scene level", "test_images": 2997, "accuracy": 0.869, "macro_f1": 0.867},
    {"task": 2, "title": "Damage state", "test_images": 1460, "accuracy": 0.794, "macro_f1": 0.794},
    {"task": 3, "title": "Spalling condition", "test_images": 837, "accuracy": 0.787, "macro_f1": 0.776},
    {"task": 4, "title": "Material type", "test_images": 979, "accuracy": 0.919, "macro_f1": 0.890},
    {"task": 5, "title": "Collapse mode", "test_images": 146, "accuracy": 0.610, "macro_f1": 0.570},
    {"task": 6, "title": "Component type", "test_images": 579, "accuracy": 0.675, "macro_f1": 0.545},
    {"task": 7, "title": "Damage level", "test_images": 498, "accuracy": 0.582, "macro_f1": 0.570},
    {"task": 8, "title": "Damage type", "test_images": 492, "accuracy": 0.516, "macro_f1": 0.464},
]

# A prediction line looks like:  "  Damage state         Undamaged          (95%)"
PRED_RE = re.compile(r"^\s{2}(?P<title>" + "|".join(re.escape(t["title"]) for t in TASKS)
                     + r")\s+(?P<label>.+?)\s+\((?P<conf>\d+(?:\.\d+)?)%\)\s*$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB (videos)
CFG = {}
_history_lock = threading.Lock()


# --------------------------------------------------------------------------- setup

def find_python(repo_dir):
    """Prefer the repo's .venv (where TensorFlow is installed), else this Python."""
    for rel in (os.path.join(".venv", "Scripts", "python.exe"),
                os.path.join(".venv", "bin", "python"),
                os.path.join("venv", "Scripts", "python.exe"),
                os.path.join("venv", "bin", "python")):
        p = os.path.join(repo_dir, rel)
        if os.path.isfile(p):
            return p
    return sys.executable


def runs_root():
    return os.path.join(CFG["repo_dir"], "runs")


def list_run_dirs():
    """Folders under runs/ that contain at least one trained model."""
    root = runs_root()
    found = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if os.path.isdir(d) and any(
                    os.path.isfile(os.path.join(d, f"task{t['number']}_{t['key']}", "model.keras"))
                    for t in TASKS):
                found.append(f"runs/{name}")
    return found


def resolve_runs_dir(rel):
    """Turn 'runs/effnet' into an absolute path, refusing anything outside runs/."""
    rel = (rel or CFG["runs_dir"]).replace("\\", "/").strip("/")
    path = os.path.abspath(os.path.join(CFG["repo_dir"], rel))
    if not path.startswith(os.path.abspath(runs_root())):
        abort(400, "runs dir must be inside runs/")
    return rel, path


def live_mode_available():
    return (os.path.isfile(os.path.join(CFG["repo_dir"], "predict.py"))
            and bool(list_run_dirs()))


def load_metrics(runs_abs):
    """Read results.json written by evaluate.py (or parse results.md)."""
    js = os.path.join(runs_abs, "results.json")
    if os.path.isfile(js):
        try:
            with open(js, encoding="utf-8") as f:
                return json.load(f), "results.json"
        except Exception:
            pass
    md = os.path.join(runs_abs, "results.md")
    if os.path.isfile(md):
        rows = []
        row_re = re.compile(r"\|\s*(\d+)\.\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)\s*\|")
        with open(md, encoding="utf-8") as f:
            for line in f:
                m = row_re.search(line)
                if m:
                    rows.append({"task": int(m[1]), "title": m[2], "test_images": int(m[3]),
                                 "accuracy": float(m[4]) / 100, "macro_f1": float(m[5])})
        if rows:
            return rows, "results.md"
    return FALLBACK_METRICS, "demo report"


# --------------------------------------------------------------------------- history

def read_history():
    if not os.path.isfile(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def add_history(entries):
    with _history_lock:
        h = read_history()
        h = entries + h
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(h[:500], f, indent=1)


# --------------------------------------------------------------------------- analysis

def assess(predictions):
    """
    Turn the 8 task outputs into an inspection priority with the reasons behind it.
    This is a simple rule set on top of the model, not part of the model itself.
    """
    p = {x["task"]: x for x in predictions}

    def is_(title, *labels):
        return title in p and p[title]["label"] in labels

    high, medium = [], []
    if is_("Damage state", "Damaged"):
        medium.append("Damage state: Damaged")
        if is_("Collapse mode", "Partial collapse", "Full collapse"):
            high.append(f"Collapse mode: {p['Collapse mode']['label']}")
        if is_("Damage level", "Heavy"):
            high.append("Damage level: Heavy")
        if is_("Damage level", "Moderate"):
            medium.append("Damage level: Moderate")
        if is_("Spalling condition", "Spalling"):
            medium.append("Spalling detected")
        if is_("Damage type", "Shear", "Combined"):
            medium.append(f"Damage type: {p['Damage type']['label']}")

    if high:
        level, title = "high", "High priority — inspect urgently"
        reasons = high + medium
    elif medium:
        level, title = "medium", "Medium priority — schedule an inspection"
        reasons = medium
    else:
        level, title = "low", "Low priority — no significant damage found"
        reasons = ["No damage indicators above the rules' thresholds"]

    low_conf = [x["task"] for x in predictions if x["confidence"] < 0.6]
    avg = sum(x["confidence"] for x in predictions) / len(predictions) if predictions else 0
    return {"level": level, "title": title, "reasons": reasons,
            "low_confidence": low_conf, "average_confidence": avg}


def extract_frames(video_path, every_seconds, max_frames):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed or not on PATH, so videos can't be split into frames.")
    stem = os.path.splitext(os.path.basename(video_path))[0]
    pattern = os.path.join(UPLOAD_DIR, f"{stem}_frame-%03d.jpg")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", video_path,
           "-vf", f"fps=1/{every_seconds}", "-frames:v", str(max_frames), "-q:v", "2", pattern]
    subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    frames = sorted(f for f in os.listdir(UPLOAD_DIR) if f.startswith(f"{stem}_frame-"))
    return [os.path.join(UPLOAD_DIR, f) for f in frames], cmd


def save_upload(fs):
    name = secure_filename(fs.filename or "image.jpg") or "image.jpg"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{uuid.uuid4().hex[:6]}_{name}"
    path = os.path.join(UPLOAD_DIR, name)
    fs.save(path)
    return path


def clean_name(path):
    """Strip the timestamp prefix that save_upload adds."""
    return re.sub(r"^\d{8}-\d{6}_[0-9a-f]{6}_", "", os.path.basename(path))


def quote(arg):
    return f'"{arg}"' if " " in arg else arg


# --------------------------------------------------------------------------- routes

@app.route("/")
def index():
    # Served as a plain file (no Jinja) so the page's JavaScript isn't parsed as a template.
    return send_from_directory(os.path.join(HERE, "templates"), "index.html")


@app.route("/api/status")
def status():
    rel, runs_abs = resolve_runs_dir(request.args.get("runs_dir"))
    metrics, source = load_metrics(runs_abs)
    live = live_mode_available() and not CFG["simulate"]
    models = [t["number"] for t in TASKS
              if os.path.isfile(os.path.join(runs_abs, f"task{t['number']}_{t['key']}", "model.keras"))]
    artifacts = {}
    for t in TASKS:
        d = os.path.join(runs_abs, f"task{t['number']}_{t['key']}")
        artifacts[t["number"]] = {f: os.path.isfile(os.path.join(d, f))
                                  for f in ("confusion_matrix.png", "curves.png", "report.txt")}
    return jsonify({
        "mode": "live" if live else "simulation",
        "repo_dir": CFG["repo_dir"],
        "python": CFG["python"] if live else sys.executable,
        "runs_dir": rel,
        "run_dirs": list_run_dirs() or [rel],
        "models_found": models,
        "tasks": TASKS,
        "metrics": metrics,
        "metrics_source": source,
        "artifacts": artifacts,
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "predict_found": os.path.isfile(os.path.join(CFG["repo_dir"], "predict.py")),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No file uploaded"}), 400
    rel_runs, _ = resolve_runs_dir(request.form.get("runs_dir"))
    every = max(0.5, float(request.form.get("every_seconds", 2)))
    max_frames = min(60, max(1, int(request.form.get("max_frames", 12))))
    live = live_mode_available() and not CFG["simulate"]

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    saved = [save_upload(f) for f in files]

    @stream_with_context
    def generate():
        def ev(**kw):
            return json.dumps(kw) + "\n"

        started = time.time()
        images, sources = [], {}
        for path in saved:
            ext = os.path.splitext(path)[1].lower()
            if ext in VIDEO_EXT:
                yield ev(type="log", stream="system", line=f"Extracting frames from {os.path.basename(path)} (1 every {every:g}s, max {max_frames}) ...")
                try:
                    frames, cmd = extract_frames(path, every, max_frames)
                except Exception as e:
                    yield ev(type="error", message=str(e))
                    continue
                yield ev(type="log", stream="system", line="$ " + " ".join(quote(c) for c in cmd))
                yield ev(type="log", stream="system", line=f"Got {len(frames)} frames.")
                for fr in frames:
                    sources[fr] = clean_name(path)
                images += frames
            elif ext in IMAGE_EXT:
                images.append(path)
            else:
                yield ev(type="error", message=f"Unsupported file type: {os.path.basename(path)}")

        if not images:
            yield ev(type="done", returncode=1, seconds=time.time() - started, results=[])
            return

        if live:
            cmd = [CFG["python"], "-u", "predict.py", "--runs-dir", rel_runs] + images
            display = ["python", "predict.py", "--runs-dir", rel_runs] + images
        else:
            cmd = [sys.executable, "-u", MOCK_SCRIPT, "--runs-dir", rel_runs] + images
            display = ["python", "predict.py", "--runs-dir", rel_runs] + images
        yield ev(type="start", mode="live" if live else "simulation",
                 command=" ".join(quote(c) for c in display), images=len(images))

        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(cmd, cwd=CFG["repo_dir"], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1, env=env)

        norm = {os.path.normcase(os.path.abspath(p)): p for p in images}
        current, results, by_image = None, [], {}

        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            stripped = line.strip()
            key = os.path.normcase(os.path.abspath(stripped)) if stripped else None
            if key and key in norm:
                current = norm[key]
                by_image[current] = []
                yield ev(type="log", stream="image", line=line)
                yield ev(type="progress", image=os.path.basename(current),
                         index=list(norm.values()).index(current) + 1, total=len(images))
                continue
            m = PRED_RE.match(line)
            if m and current:
                t = TASK_BY_TITLE[m["title"]]
                pred = {"task": t["title"], "number": t["number"], "label": m["label"].strip(),
                        "confidence": float(m["conf"]) / 100, "classes": t["classes"]}
                by_image[current].append(pred)
                yield ev(type="log", stream="prediction", line=line)
                continue
            kind = "warning" if re.search(r"WARNING|W0000|warn", line, re.I) else \
                   "error" if re.search(r"Traceback|Error|Exception", line) else "info"
            yield ev(type="log", stream=kind, line=line)

        proc.wait()
        now = datetime.now().isoformat(timespec="seconds")
        for img in images:
            preds = sorted(by_image.get(img, []), key=lambda x: x["number"])
            if not preds:
                continue
            results.append({
                "id": uuid.uuid4().hex[:10],
                "image": os.path.basename(img),
                "source": sources.get(img),
                "original_name": clean_name(img),
                "time": now,
                "runs_dir": rel_runs,
                "mode": "live" if live else "simulation",
                "predictions": preds,
                "assessment": assess(preds),
            })
        if results:
            add_history(results)
        yield ev(type="done", returncode=proc.returncode, seconds=round(time.time() - started, 1),
                 results=results)

    return Response(generate(), mimetype="application/x-ndjson",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


@app.route("/api/history", methods=["GET", "DELETE"])
def history():
    if request.method == "DELETE":
        with _history_lock:
            if os.path.isfile(HISTORY_FILE):
                os.remove(HISTORY_FILE)
        return jsonify({"ok": True})
    return jsonify(read_history())


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def delete_history_entry(entry_id):
    with _history_lock:
        h = [e for e in read_history() if e.get("id") != entry_id]
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(h, f, indent=1)
    return jsonify({"ok": True})


@app.route("/uploads/<path:name>")
def uploads(name):
    return send_from_directory(UPLOAD_DIR, name)


@app.route("/runs-file/<int:task>/<name>")
def runs_file(task, name):
    if name not in ("confusion_matrix.png", "curves.png", "report.txt"):
        abort(404)
    _, runs_abs = resolve_runs_dir(request.args.get("runs_dir"))
    t = next((t for t in TASKS if t["number"] == task), None)
    if not t:
        abort(404)
    return send_from_directory(os.path.join(runs_abs, f"task{t['number']}_{t['key']}"), name)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Building condition dashboard")
    ap.add_argument("--repo-dir", default=os.path.dirname(HERE),
                    help="Folder that contains predict.py (default: the folder above this one)")
    ap.add_argument("--runs-dir", default="runs/effnet", help="Trained models folder (default: runs/effnet)")
    ap.add_argument("--python", default=None, help="Python that has TensorFlow (default: repo .venv if found)")
    ap.add_argument("--simulate", action="store_true", help="Use made-up predictions (UI testing only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    CFG["repo_dir"] = os.path.abspath(args.repo_dir)
    CFG["runs_dir"] = args.runs_dir.replace("\\", "/")
    CFG["python"] = args.python or find_python(CFG["repo_dir"])
    CFG["simulate"] = args.simulate
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    live = live_mode_available() and not args.simulate
    print("\n  Building Condition Dashboard")
    print(f"  Repo folder : {CFG['repo_dir']}")
    print(f"  Models      : {CFG['runs_dir']}")
    print(f"  Python      : {CFG['python']}")
    if live:
        print("  Mode        : LIVE (runs predict.py)")
    else:
        why = "--simulate flag" if args.simulate else "predict.py or trained models not found"
        print(f"  Mode        : SIMULATION ({why}) - results are made up!")
    print(f"\n  Open http://{args.host}:{args.port} in your browser\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
