import os, sys

# ── Log file setup — absolute path ────────────────────────
_dir = os.path.dirname(os.path.abspath(__file__))
_log = os.path.join(_dir, "_recognize_error.log")
with open(_log, 'w') as _f:
    _f.write(f"Python: {sys.executable}\n")
    _f.write(f"Dir: {_dir}\n")
    _f.write(f"--- Starting ---\n")

def _crash(msg):
    with open(_log, 'a') as f:
        f.write(msg + '\n')
    print(msg, flush=True)

_crash("os, sys OK")

# Always add script dir to path first
if _dir not in sys.path:
    sys.path.insert(0, _dir)

# ── Stdlib imports ─────────────────────────────────────────
import time, json, threading, urllib.request
from collections import deque
_crash("stdlib OK")

# ── NumPy ──────────────────────────────────────────────────
try:
    import numpy as np
    _crash("numpy OK")
except Exception as e:
    _crash(f"FAILED numpy: {e}")
    sys.exit(1)

# ── OpenCV ─────────────────────────────────────────────────
try:
    import cv2
    _crash("cv2 OK")
except Exception as e:
    _crash(f"FAILED cv2: {e}")
    sys.exit(1)

# ── Torch ──────────────────────────────────────────────────
try:
    import torch, torch.nn as nn
    _crash("torch OK")
except Exception as e:
    _crash(f"FAILED torch: {e}")
    sys.exit(1)

# ── MediaPipe ──────────────────────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    from mediapipe.tasks.python.core.base_options import BaseOptions
    _crash("mediapipe OK")
except Exception as e:
    _crash(f"FAILED mediapipe: {e}")
    sys.exit(1)


# ── Load config ────────────────────────────────────────────
try:
    _cfg_path = os.path.join(_dir, "_recognize_config.json")
    with open(_cfg_path) as f:
        _cfg = json.load(f)
    _crash(f"Config OK: {_cfg}")
except Exception as e:
    _crash(f"FAILED config: {e}")
    sys.exit(1)

MODEL_PATH      = _cfg["model_path"]
TASK_PATH       = _cfg["task_path"]
FLASK_URL       = _cfg.get("flask_url", "http://127.0.0.1:5000")
SEQUENCE_LENGTH = 40
FEATURE_DIM     = 63
CONF_THRESHOLD  = 0.50

# ── Load model ─────────────────────────────────────────────
try:
    _crash(f"Loading model: {MODEL_PATH}")
    checkpoint  = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    sentences   = checkpoint["sentences"]
    NUM_CLASSES = len(sentences)
    _crash(f"Model OK — {NUM_CLASSES} sentences: {sentences}")
except Exception as e:
    import traceback
    _crash(f"FAILED model: {e}\n{traceback.format_exc()}")
    sys.exit(1)

class SentenceLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(FEATURE_DIM, 128, 2, batch_first=True, dropout=0.3, bidirectional=True)
        self.attn = nn.Linear(256, 1)
        self.fc   = nn.Linear(256, NUM_CLASSES)
        self.drop = nn.Dropout(0.3)
    def forward(self, x):
        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        return self.fc(self.drop(torch.sum(w * out, dim=1)))

try:
    model = SentenceLSTM()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    _crash("Weights loaded OK")
except Exception as e:
    import traceback
    _crash(f"FAILED weights: {e}\n{traceback.format_exc()}")
    sys.exit(1)

# ── Feature extraction ─────────────────────────────────────
def extract_frame(landmarks):
    features = []
    wrist, mid_mcp = landmarks[0], landmarks[9]
    palm_size = np.sqrt((mid_mcp.x-wrist.x)**2+(mid_mcp.y-wrist.y)**2) + 1e-6
    for lm in landmarks:
        features.extend([float((lm.x-wrist.x)/palm_size),
                         float((lm.y-wrist.y)/palm_size),
                         float((lm.z-wrist.z)/palm_size)])
    return np.array(features, dtype=np.float32)

def extract_sequence(landmark_list):
    lms = list(landmark_list)
    while len(lms) < SEQUENCE_LENGTH: lms.append(lms[-1])
    lms = lms[-SEQUENCE_LENGTH:]
    return np.array([extract_frame(l) for l in lms], dtype=np.float32)

def post_scores(scores, sentence, conf):
    try:
        body = json.dumps({"scores": scores, "last_sentence": sentence or "", "last_conf": conf}).encode()
        req  = urllib.request.Request(f"{FLASK_URL}/api/recognition/update",
                                      data=body, headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=0.3)
    except: pass

def predict(landmark_sequence):
    try:
        features = extract_sequence(landmark_sequence)
        with torch.no_grad():
            out   = model(torch.FloatTensor(features).unsqueeze(0))
            probs = torch.softmax(out, dim=1)[0].tolist()
            scores = {sentences[i]: probs[i] for i in range(len(sentences))}
            best_conf = max(probs)
            best_idx  = probs.index(best_conf)
            if best_conf < CONF_THRESHOLD:
                post_scores(scores, None, best_conf)
                return None, best_conf
            post_scores(scores, sentences[best_idx], best_conf)
            return sentences[best_idx], best_conf
    except: return None, 0.0

# ── TTS ───────────────────────────────────────────────────
def speak(text):
    def _do():
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            _crash(f"TTS error: {e}")
    threading.Thread(target=_do, daemon=True).start()

# ── MediaPipe setup ────────────────────────────────────────
try:
    latest_result = None
    last_ts = 0

    def on_result(result, img, ts):
        global latest_result
        latest_result = result

    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=TASK_PATH),
        running_mode=RunningMode.LIVE_STREAM, num_hands=1,
        min_hand_detection_confidence=0.7,
        result_callback=on_result,
    )
    detector = HandLandmarker.create_from_options(opts)
    _crash("MediaPipe detector OK")
except Exception as e:
    import traceback
    _crash(f"FAILED mediapipe detector: {e}\n{traceback.format_exc()}")
    sys.exit(1)

# ── Camera ─────────────────────────────────────────────────
try:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("cv2.VideoCapture(0) failed to open")
    _crash("Camera opened OK")
except Exception as e:
    _crash(f"FAILED camera: {e}")
    sys.exit(1)

frame_buffer        = deque(maxlen=SEQUENCE_LENGTH)
current_sentence    = ""
last_sentence       = ""
last_detect_time    = time.time()
last_predict_time   = 0.0   # cooldown between predictions
total_recognized    = 0
PREDICT_COOLDOWN    = 2.5   # seconds between predictions
# Stability: hand must be visible for this many consecutive frames before predicting
STABILITY_FRAMES    = 15
hand_visible_frames = 0

_crash("Starting main loop...")
print("\n" + "="*55, flush=True)
print("  Sentence Recognizer — Show your trained gestures!", flush=True)
print("  ENTER=speak  R=reset  C=clear  Q=quit", flush=True)
print("="*55+"\n", flush=True)

# ── Main loop ─────────────────────────────────────────────
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)

        # Raw frame to MediaPipe
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts = time.monotonic_ns() // 1_000_000
        if ts <= last_ts: ts = last_ts + 1
        last_ts = ts
        detector.detect_async(mp_img, ts)

        detected, confidence = None, 0.0

        if latest_result and latest_result.hand_landmarks:
            hand = latest_result.hand_landmarks[0]
            last_detect_time    = time.time()
            hand_visible_frames += 1
            frame_buffer.append(hand)

            # Only predict when:
            # 1. Buffer is full
            # 2. Hand has been visible for STABILITY_FRAMES consecutive frames
            # 3. Cooldown has passed since last prediction
            now = time.time()
            if (len(frame_buffer) == SEQUENCE_LENGTH
                    and hand_visible_frames >= STABILITY_FRAMES
                    and now - last_predict_time >= PREDICT_COOLDOWN):

                sentence, conf = predict(list(frame_buffer))
                if sentence:
                    detected, confidence  = sentence, conf
                    last_predict_time     = now
                    if sentence != current_sentence:
                        current_sentence  = sentence
                        last_sentence     = sentence
                        total_recognized += 1
                        speak(sentence)
                        print(f"Recognized: {sentence} ({conf:.0%})", flush=True)
                    frame_buffer.clear()
                    hand_visible_frames = 0
        else:
            hand_visible_frames = 0
            if time.time() - last_detect_time > 2.0:
                current_sentence = ""

        display = frame

        h, w = display.shape[:2]

        if latest_result and latest_result.hand_landmarks:
            hand = latest_result.hand_landmarks[0]
            for lm in hand:
                cv2.circle(display, (int(lm.x*w), int(lm.y*h)), 4, (50, 100, 255), -1)

        # UI — top bar
        cv2.rectangle(display, (0,0), (w,110), (230,230,230), -1)
        cv2.line(display, (0,110), (w,110), (190,190,190), 1)
        if detected:
            cv2.putText(display, "DETECTED:", (20,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 1)
            cv2.putText(display, detected,    (20,85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,140,60),   2)
            cv2.putText(display, f"{confidence:.0%}", (w-110,60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,140,60), 2)
        else:
            cv2.putText(display, "Sign a sentence...", (20,65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (160,160,160), 2)

        # Buffer bar
        buf_pct = len(frame_buffer) / SEQUENCE_LENGTH
        cv2.rectangle(display, (w-270,15), (w-20,28),                   (200,200,200), -1)
        cv2.rectangle(display, (w-270,15), (w-270+int(buf_pct*250),28), (0,160,80),    -1)
        cv2.putText(display, "Buffer", (w-270,12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130,130,130), 1)

        # Bottom bar
        cv2.rectangle(display, (0,h-80), (w,h), (230,230,230), -1)
        cv2.line(display, (0,h-80), (w,h-80), (190,190,190), 1)
        cv2.putText(display, f"Last: {last_sentence or '...'}", (20,h-48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40,40,40), 2)
        cv2.putText(display, "ENTER=speak  R=reset  C=clear  Q=quit", (20,h-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1)
        cv2.putText(display, f"Total: {total_recognized}", (w-130,h-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1)

        cv2.imshow("Sentence Recognizer — SignAR", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): break
        elif key == 13:
            if current_sentence: speak(current_sentence); frame_buffer.clear()
        elif key == ord("r"):
            current_sentence = ""; frame_buffer.clear()
            print("Reset", flush=True)
        elif key == ord("c"):
            current_sentence = last_sentence = ""; frame_buffer.clear()
            print("Cleared", flush=True)

except Exception as e:
    import traceback
    _crash(f"MAIN LOOP CRASH: {e}\n{traceback.format_exc()}")

finally:
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    _crash(f"Session ended. Total recognized: {total_recognized}")