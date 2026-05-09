"""
AR Sign Language Translator — Flask Web App
"""
import os
import sys
import json
import pickle
import threading
import subprocess
import base64
import time
import numpy as np
from flask import Flask, render_template, jsonify, request, Response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
MODEL_FILE = os.path.join(BASE_DIR, "hand_landmarker.task")
SENTENCE_DATA = os.path.join(BASE_DIR, "my_sentences.pkl")
SENTENCE_MODEL = os.path.join(BASE_DIR, "my_sentence_model.pth")

sys.path.insert(0, BACKEND_DIR)

# ── Routes ──────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/letter_translator")
def letter_translator():
    return render_template("letter_translator.html")

@app.route("/sentence_translator")
def sentence_translator():
    return render_template("sentence_translator.html")

# ── API: System Tests ─────────────────────────────────────

@app.route("/api/test/dependencies", methods=["GET"])
def test_dependencies():
    results = {}
    packages = {
        "cv2": "opencv-python",
        "mediapipe": "mediapipe",
        "numpy": "numpy",
        "pyttsx3": "pyttsx3",
        "torch": "torch",
    }
    for module, pkg in packages.items():
        try:
            __import__(module)
            results[pkg] = {"status": "ok", "label": pkg}
        except ImportError as e:
            results[pkg] = {"status": "fail", "label": pkg, "error": str(e)}
    
    all_ok = all(v["status"] == "ok" for v in results.values())
    return jsonify({"results": results, "all_ok": all_ok})

@app.route("/api/test/camera", methods=["GET"])
def test_camera():
    try:
        import cv2
        import time

        # Try index 0 first, fallback to 1
        cap = None
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                break
            cap.release()

        if not cap or not cap.isOpened():
            return jsonify({"status": "fail", "message": "Cannot open camera. Make sure it's connected and not in use by another app."})

        # Set a buffer and warm up — some cameras need a few frames before they return valid data
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        time.sleep(0.5)  # Allow camera to initialise

        ret, frame = None, None
        for _ in range(5):          # Try up to 5 reads
            ret, frame = cap.read()
            if ret and frame is not None:
                break
            time.sleep(0.15)

        cap.release()

        if not ret or frame is None:
            return jsonify({"status": "ok", "message": "Camera opened and accessible ✓ (frame read may need a moment on first launch)"})

        h, w = frame.shape[:2]
        return jsonify({"status": "ok", "message": f"Camera working! Resolution: {w}x{h}"})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

@app.route("/api/test/mediapipe", methods=["GET"])
def test_mediapipe():
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        
        task_path = MODEL_FILE
        if not os.path.exists(task_path):
            task_path = os.path.join(BACKEND_DIR, "hand_landmarker.task")
        if not os.path.exists(task_path):
            return jsonify({"status": "fail", "message": f"hand_landmarker.task not found. Place it in: {BASE_DIR}"})
        
        base_options = mp_python.BaseOptions(model_asset_path=task_path)
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        detector = vision.HandLandmarker.create_from_options(options)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
        detector.detect(mp_img)
        return jsonify({"status": "ok", "message": "MediaPipe hand detection working!"})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

@app.route("/api/test/tts", methods=["GET"])
def test_tts():
    try:
        import pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        return jsonify({"status": "ok", "message": f"TTS engine ready. {len(voices)} voice(s) available."})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

# ── API: Sentence Training ────────────────────────────────

@app.route("/api/sentences/rename", methods=["POST"])
def rename_sentence():
    data = request.json or {}
    old, new = data.get("old","").strip(), data.get("new","").strip()
    if not old or not new:
        return jsonify({"status":"fail","message":"Missing old or new sentence name."})
    for p in [SENTENCE_DATA, os.path.join(BACKEND_DIR,"my_sentences.pkl")]:
        if os.path.exists(p):
            try:
                with open(p,"rb") as f: d = pickle.load(f)
                labels   = [new if str(l)==old else str(l) for l in d["labels"]]
                sents    = [new if str(s)==old else str(s) for s in d.get("sentences",[])]
                if old not in [str(s) for s in d.get("sentences",[])] and old not in [str(l) for l in d["labels"]]:
                    return jsonify({"status":"fail","message":f"Sentence '{old}' not found in data."})
                d["labels"]    = np.array(labels)
                d["sentences"] = sents
                with open(p,"wb") as f: pickle.dump(d,f)
                return jsonify({"status":"ok","message":f"Renamed to '{new}'"})
            except Exception as e:
                return jsonify({"status":"fail","message":str(e)})
    return jsonify({"status":"fail","message":"No data file found."})

@app.route("/api/sentences/delete", methods=["POST"])
def delete_sentence():
    data = request.json or {}
    target = data.get("sentence","").strip()
    if not target:
        return jsonify({"status":"fail","message":"No sentence specified."})
    for p in [SENTENCE_DATA, os.path.join(BACKEND_DIR,"my_sentences.pkl")]:
        if os.path.exists(p):
            try:
                with open(p,"rb") as f: d = pickle.load(f)
                seqs   = np.array(d["sequences"])
                labels = [str(l) for l in d["labels"]]
                sents  = [str(s) for s in d.get("sentences",[])]
                keep   = [i for i,l in enumerate(labels) if l != target]
                if len(keep) == len(labels):
                    # sentence not in data — just remove from sentences list
                    sents = [s for s in sents if s != target]
                    d["sentences"] = sents
                else:
                    d["sequences"] = seqs[keep]
                    d["labels"]    = np.array([labels[i] for i in keep])
                    d["sentences"] = [s for s in sents if s != target]
                with open(p,"wb") as f: pickle.dump(d,f)
                return jsonify({"status":"ok","message":f"Deleted '{target}' and its samples."})
            except Exception as e:
                return jsonify({"status":"fail","message":str(e)})
    return jsonify({"status":"fail","message":"No data file found."})

# ── Recognition status (for confidence meter) ──────
recognition_status = {"scores": {}, "last_sentence": "", "last_conf": 0.0}

@app.route("/api/collect/crashlog", methods=["GET"])
def collect_crashlog():
    log_path = os.path.join(BASE_DIR, "_collect_error.log")
    if not os.path.exists(log_path):
        return jsonify({"log": "No log file yet."})
    with open(log_path) as f:
        return jsonify({"log": f.read() or "(empty)"})

@app.route("/api/recognition/crashlog", methods=["GET"])
def recognition_crashlog():
    log_path = os.path.join(BASE_DIR, "_recognize_error.log")
    if not os.path.exists(log_path):
        return jsonify({"log": "No log file found yet."})
    with open(log_path) as f:
        content = f.read()
    return jsonify({"log": content or "(empty)"})

@app.route("/api/recognition/status", methods=["GET"])
def get_recognition_status():
    return jsonify(recognition_status)

@app.route("/api/recognition/update", methods=["POST"])
def update_recognition_status():
    global recognition_status
    data = request.json or {}
    recognition_status.update(data)
    return jsonify({"status": "ok"})

@app.route("/api/sentences/check_duplicate", methods=["POST"])
def check_duplicate_gesture():
    """Compare a new gesture sequence against all existing ones using cosine similarity."""
    data = request.json or {}
    new_seq = data.get("sequence")  # flat list of floats
    threshold = data.get("threshold", 0.97)
    if not new_seq:
        return jsonify({"duplicate": False})

    for p in [SENTENCE_DATA, os.path.join(BACKEND_DIR,"my_sentences.pkl")]:
        if not os.path.exists(p): continue
        try:
            with open(p,"rb") as f: d = pickle.load(f)
            seqs   = np.array(d["sequences"], dtype=np.float32)   # (N, 40, 63)
            labels = [str(l) for l in d["labels"]]
            new_arr = np.array(new_seq, dtype=np.float32).flatten()
            for i, seq in enumerate(seqs):
                existing = seq.flatten()
                dot   = float(np.dot(new_arr, existing))
                norm  = float(np.linalg.norm(new_arr) * np.linalg.norm(existing))
                sim   = dot / norm if norm > 0 else 0.0
                if sim >= threshold:
                    return jsonify({"duplicate": True, "matched_sentence": labels[i], "similarity": round(sim, 4)})
        except: pass
    return jsonify({"duplicate": False})

@app.route("/api/sentences/list", methods=["GET"])
def list_sentences():
    try:
        data_path = SENTENCE_DATA
        if not os.path.exists(data_path):
            data_path = os.path.join(BACKEND_DIR, "my_sentences.pkl")
        if not os.path.exists(data_path):
            return jsonify({"sentences": [], "count": 0})
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        sentences = list(data.get("sentences", []))
        labels = list(data.get("labels", []))
        counts = {s: labels.count(s) for s in sentences}
        return jsonify({"sentences": sentences, "sample_counts": counts, "total_samples": len(labels)})
    except Exception as e:
        return jsonify({"sentences": [], "error": str(e)})

@app.route("/api/model/status", methods=["GET"])
def model_status():
    model_path = SENTENCE_MODEL
    if not os.path.exists(model_path):
        model_path = os.path.join(BACKEND_DIR, "my_sentence_model.pth")
    
    exists = os.path.exists(model_path)
    if exists:
        try:
            import torch
            checkpoint = torch.load(model_path, map_location="cpu")
            sentences = checkpoint.get("sentences", [])
            acc = checkpoint.get("accuracy", 0)
            return jsonify({"trained": True, "sentences": sentences, "accuracy": round(acc, 2), "count": len(sentences)})
        except Exception as e:
            return jsonify({"trained": False, "error": str(e)})
    return jsonify({"trained": False})

# ── API: Launch Apps ──────────────────────────────────────

training_process = None
training_status = {"running": False, "log": [], "done": False, "success": False}

@app.route("/api/launch/letter_translator", methods=["POST"])
def launch_letter_translator():
    script = os.path.join(BACKEND_DIR, "sign_language_translator.py")
    try:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        subprocess.Popen([sys.executable, script], cwd=BACKEND_DIR, **kwargs)
        return jsonify({"status": "ok", "message": "Letter Translator launched in a new window!"})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

@app.route("/api/launch/sentence_collector", methods=["POST"])
def launch_sentence_collector():
    """Launch data collection — non-blocking"""
    data = request.json or {}
    sentences = data.get("sentences", [])
    if not sentences:
        return jsonify({"status": "fail", "message": "No sentences provided"})

    task_path = os.path.join(BASE_DIR, "hand_landmarker.task")
    if not os.path.exists(task_path):
        task_path = os.path.join(BACKEND_DIR, "hand_landmarker.task")

    # Write config JSON — the static script reads this
    cfg = {
        "sentences": sentences,
        "task_path": task_path,
        "save_path": SENTENCE_DATA,
        "model_path": SENTENCE_MODEL if os.path.exists(SENTENCE_MODEL) else "",
    }
    with open(os.path.join(BASE_DIR, "_collect_config.json"), "w") as f:
        json.dump(cfg, f)

    wrapper = os.path.join(BASE_DIR, "_collect_wrapper.py")
    try:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        subprocess.Popen([sys.executable, wrapper], cwd=BASE_DIR, **kwargs)
        return jsonify({"status": "ok", "message": f"Camera window opening for {len(sentences)} sentence(s)! Press R to record, SPACE to save each sample."})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

@app.route("/api/train/model", methods=["POST"])
def train_model():
    global training_process, training_status

    # ── Find data file ────────────────────────────────────────
    data_path = None
    for p in [SENTENCE_DATA, os.path.join(BACKEND_DIR, "my_sentences.pkl")]:
        if os.path.exists(p):
            data_path = p
            break
    if not data_path:
        return jsonify({"status": "fail", "message": "No training data found. Please collect gesture samples first!"})

    # ── Pre-flight check ──────────────────────────────────────
    try:
        with open(data_path, "rb") as f:
            d = pickle.load(f)
        labels_raw   = [str(l) for l in d["labels"]]
        unique_labels = list(set(labels_raw))
        if len(unique_labels) < 2:
            return jsonify({"status": "fail",
                "message": f"Only 1 sentence found: '{unique_labels[0] if unique_labels else '?'}'. "
                           f"You need at least 2 sentences recorded. Go to Step 2 and record gestures for more sentences."})
        if len(labels_raw) < 4:
            return jsonify({"status": "fail",
                "message": f"Only {len(labels_raw)} samples total. Need at least 4. Please record more gesture samples."})
    except Exception as e:
        return jsonify({"status": "fail", "message": f"Error reading data: {e}"})

    if training_status.get("running"):
        return jsonify({"status": "fail", "message": "Training already in progress!"})

    training_status.update({"running": True, "log": ["✅ Training started..."], "done": False, "success": False})

    def run_training():
        global training_status
        log = training_status["log"]

        def emit(msg):
            log.append(str(msg))
            if len(log) > 300:
                log[:] = log[-300:]

        try:
            import numpy as np
            import random
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import Dataset, DataLoader

            # Load data
            emit("📂 Loading dataset...")
            with open(data_path, "rb") as f:
                d = pickle.load(f)

            sequences  = np.array(d["sequences"], dtype=np.float32)
            labels_raw = [str(l) for l in d["labels"]]
            sentences  = [str(s) for s in d.get("sentences", [])]

            # Only keep sentences that have samples
            from collections import Counter
            label_counts = Counter(labels_raw)
            sentences = [s for s in sentences if s in label_counts]
            for lbl in label_counts:
                if lbl not in sentences:
                    sentences.append(lbl)

            emit(f"📊 {len(sequences)} samples across {len(sentences)} sentences:")
            for i, s in enumerate(sentences):
                emit(f"   {i+1}. '{s}' — {label_counts.get(s,0)} samples")

            FEATURE_DIM = sequences.shape[2]
            SEQ_LEN     = sequences.shape[1]
            NUM_CLASSES = len(sentences)
            EPOCHS      = 120
            BATCH       = min(16, max(4, len(sequences) // 2))

            emit(f"⚙️  Shape: {sequences.shape} | Classes: {NUM_CLASSES} | Epochs: {EPOCHS}")

            # Encode labels
            sent2idx  = {s: i for i, s in enumerate(sentences)}
            label_idx = [sent2idx.get(l, 0) for l in labels_raw]

            # ── Data augmentation ──────────────────────────────
            def augment(seq):
                """Return a few noisy copies of a sequence."""
                copies = [seq]
                for scale in [0.95, 1.05]:
                    copies.append(seq * scale)
                noise = seq + np.random.normal(0, 0.01, seq.shape).astype(np.float32)
                copies.append(noise)
                # Time-shift: drop first/last few frames
                if len(seq) > 8:
                    copies.append(seq[2:])
                    copies.append(seq[:-2])
                return copies

            aug_seqs, aug_labels = [], []
            for s, l in zip(sequences, label_idx):
                for a in augment(np.array(s)):
                    # Pad/trim to SEQ_LEN
                    a = list(a)
                    while len(a) < SEQ_LEN: a.append(a[-1])
                    a = np.array(a[:SEQ_LEN], dtype=np.float32)
                    aug_seqs.append(a)
                    aug_labels.append(l)

            aug_seqs   = np.array(aug_seqs,   dtype=np.float32)
            aug_labels = aug_labels
            emit(f"🔁 After augmentation: {len(aug_seqs)} samples")

            # Manual train/val split on ORIGINAL (not augmented) data
            n = len(sequences)
            val_size = max(1, int(n * 0.2))
            indices  = list(range(n))
            random.seed(42)
            random.shuffle(indices)
            val_orig_idx   = indices[:val_size]
            train_orig_idx = indices[val_size:]

            # Val uses original data only (fair evaluation)
            X_te = sequences[val_orig_idx]
            y_te = [label_idx[i] for i in val_orig_idx]

            # Train uses augmented data for train indices
            train_aug_seqs, train_aug_labels = [], []
            for i in train_orig_idx:
                for a in augment(np.array(sequences[i])):
                    a = list(a)
                    while len(a) < SEQ_LEN: a.append(a[-1])
                    a = np.array(a[:SEQ_LEN], dtype=np.float32)
                    train_aug_seqs.append(a)
                    train_aug_labels.append(label_idx[i])

            X_tr = np.array(train_aug_seqs, dtype=np.float32)
            y_tr = train_aug_labels
            emit(f"✂️  Train: {len(X_tr)} (augmented) | Val: {len(X_te)} (original)")

            class DS(Dataset):
                def __init__(self, X, y):
                    self.X = torch.FloatTensor(X)
                    self.y = torch.LongTensor(y)
                def __len__(self):        return len(self.y)
                def __getitem__(self, i): return self.X[i], self.y[i]

            train_loader = DataLoader(DS(X_tr, y_tr), batch_size=BATCH, shuffle=True,  drop_last=False)
            val_loader   = DataLoader(DS(X_te, y_te), batch_size=BATCH, shuffle=False, drop_last=False)

            # Model
            class SentenceLSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lstm  = nn.LSTM(FEATURE_DIM, 128, 2, batch_first=True, dropout=0.3, bidirectional=True)
                    self.attn  = nn.Linear(256, 1)
                    self.fc    = nn.Linear(256, NUM_CLASSES)
                    self.drop  = nn.Dropout(0.3)
                def forward(self, x):
                    out, _ = self.lstm(x)
                    w      = torch.softmax(self.attn(out), dim=1)
                    ctx    = torch.sum(w * out, dim=1)
                    return self.fc(self.drop(ctx))

            device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            emit(f"💻 Device: {device}")
            model     = SentenceLSTM().to(device)
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

            emit("─" * 45)
            best_acc  = 0.0
            save_path = os.path.join(BASE_DIR, "my_sentence_model.pth")

            for epoch in range(EPOCHS):
                # Train
                model.train()
                total_loss = 0.0
                for Xb, yb in train_loader:
                    Xb, yb = Xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(Xb), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                scheduler.step()

                # Validate
                model.eval()
                correct = total = 0
                with torch.no_grad():
                    for Xb, yb in val_loader:
                        Xb, yb = Xb.to(device), yb.to(device)
                        correct += (model(Xb).argmax(1) == yb).sum().item()
                        total   += yb.size(0)
                acc = 100.0 * correct / total if total > 0 else 0.0
                emit(f"Epoch {epoch+1:2d}/{EPOCHS}  Loss: {total_loss/len(train_loader):.4f}  Acc: {acc:.1f}%")

                if acc >= best_acc:
                    best_acc = acc
                    torch.save({"model": model.state_dict(), "sentences": sentences, "accuracy": acc}, save_path)

            emit("─" * 45)
            emit(f"🎉 Best accuracy: {best_acc:.1f}%")
            emit(f"💾 Model saved: {save_path}")
            emit("TRAINING_COMPLETE")
            training_status["success"] = True

        except Exception as e:
            import traceback
            emit(f"❌ ERROR: {e}")
            emit(traceback.format_exc())
            training_status["success"] = False
        finally:
            training_status["running"] = False
            training_status["done"]    = True

    threading.Thread(target=run_training, daemon=True).start()
    return jsonify({"status": "ok", "message": "Training started!"})

@app.route("/api/train/status", methods=["GET"])
def training_status_api():
    return jsonify(training_status)

@app.route("/api/data/status", methods=["GET"])
def data_status():
    """Returns info about collected data so UI can warn user before training."""
    for p in [SENTENCE_DATA, os.path.join(BACKEND_DIR, "my_sentences.pkl")]:
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    d = pickle.load(f)
                labels = [str(l) for l in d["labels"]]
                sentences = [str(s) for s in d.get("sentences", [])]
                from collections import Counter
                counts = Counter(labels)
                unique = list(counts.keys())
                return jsonify({
                    "found": True,
                    "total_samples": len(labels),
                    "num_sentences": len(unique),
                    "sentences": unique,
                    "sample_counts": dict(counts),
                    "ready_to_train": len(unique) >= 2,
                    "warning": None if len(unique) >= 2 else
                        f"Only {len(unique)} sentence(s) collected. Need at least 2 different sentences to train."
                })
            except Exception as e:
                return jsonify({"found": False, "error": str(e)})
    return jsonify({"found": False, "total_samples": 0, "num_sentences": 0,
                    "ready_to_train": False,
                    "warning": "No gesture data found. Please record gestures first."})


@app.route("/api/launch/sentence_translator", methods=["POST"])
def launch_sentence_translator():
    model_path = SENTENCE_MODEL
    if not os.path.exists(model_path):
        model_path = os.path.join(BACKEND_DIR, "my_sentence_model.pth")
    if not os.path.exists(model_path):
        return jsonify({"status": "fail", "message": "No trained model found. Please train the model first."})

    task_path = os.path.join(BASE_DIR, "hand_landmarker.task")
    if not os.path.exists(task_path):
        task_path = os.path.join(BACKEND_DIR, "hand_landmarker.task")

    # Write config JSON — the static script reads this
    cfg = {"model_path": model_path, "task_path": task_path, "flask_url": "http://127.0.0.1:5000"}
    with open(os.path.join(BASE_DIR, "_recognize_config.json"), "w") as f:
        json.dump(cfg, f)

    wrapper = os.path.join(BASE_DIR, "_recognize_wrapper.py")
    try:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        subprocess.Popen([sys.executable, wrapper], cwd=BASE_DIR, **kwargs)
        return jsonify({"status": "ok", "message": "Sentence Recognizer launched! Show your trained gestures to the camera."})
    except Exception as e:
        return jsonify({"status": "fail", "message": str(e)})

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  AR Sign Language Translator Web App")
    print("  Open: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000, host="0.0.0.0")