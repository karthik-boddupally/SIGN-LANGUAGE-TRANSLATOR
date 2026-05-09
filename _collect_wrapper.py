import sys, os, time, cv2, pickle, json, numpy as np
from collections import deque
import mediapipe as mp
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_dir = os.path.dirname(os.path.abspath(__file__))
_log = os.path.join(_dir, "_collect_error.log")
def _crash(msg):
    with open(_log, 'a') as f: f.write(msg + '\n')
    print(msg, flush=True)
with open(_log, 'w') as f: f.write(f"Python: {sys.executable}\n")
_crash("imports OK")

_cfg_path = os.path.join(_dir, "_collect_config.json")
with open(_cfg_path) as f:
    _cfg = json.load(f)

CUSTOM_SENTENCES = _cfg["sentences"]
TASK_PATH        = _cfg["task_path"]
SAVE_PATH        = _cfg["save_path"]
MODEL_PATH       = _cfg.get("model_path", "")
SEQUENCE_LENGTH  = 40
FEATURE_DIM      = 63

# ── Load existing trained model for duplicate-gesture detection ──
_trained_model    = None
_trained_sentences = []

if MODEL_PATH and os.path.exists(MODEL_PATH):
    try:
        import torch, torch.nn as nn
        _ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        _trained_sentences = _ckpt.get("sentences", [])
        _NC = len(_trained_sentences)

        class _LSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(FEATURE_DIM, 128, 2, batch_first=True, dropout=0.3, bidirectional=True)
                self.attn = nn.Linear(256, 1)
                self.fc   = nn.Linear(256, _NC)
                self.drop = nn.Dropout(0.3)
            def forward(self, x):
                out, _ = self.lstm(x)
                w = torch.softmax(self.attn(out), dim=1)
                return self.fc(self.drop(torch.sum(w * out, dim=1)))

        _trained_model = _LSTM()
        _trained_model.load_state_dict(_ckpt["model"])
        _trained_model.eval()
        _crash(f"Loaded existing model — {_NC} trained sentences: {_trained_sentences}")
    except Exception as e:
        _crash(f"Could not load model (OK if first training): {e}")
        _trained_model = None


def model_predicts_as(seq_np, current_sentence):
    """
    Compare new gesture against ALL saved samples in the pkl file using cosine similarity.
    If any sample from a DIFFERENT sentence scores >= 0.75 similarity → block.
    This is more reliable than model confidence for partial/overlapping gestures.
    """
    if not os.path.exists(SAVE_PATH):
        return None, 0.0

    try:
        with open(SAVE_PATH, "rb") as f:
            data = pickle.load(f)
        existing_seqs   = data.get("sequences", [])
        existing_labels = data.get("labels", [])

        if not existing_seqs:
            return None, 0.0

        new_flat = seq_np.flatten().astype(np.float32)
        new_norm = np.linalg.norm(new_flat)
        if new_norm == 0:
            return None, 0.0

        best_sim  = 0.0
        best_sent = None

        for seq, label in zip(existing_seqs, existing_labels):
            if str(label) == str(current_sentence):
                continue  # skip same sentence samples
            e_flat = np.array(seq, dtype=np.float32).flatten()
            e_norm = np.linalg.norm(e_flat)
            if e_norm == 0:
                continue
            sim = float(np.dot(new_flat, e_flat) / (new_norm * e_norm))
            _crash(f"[SIM CHECK] vs '{label}': {sim:.3f}")
            if sim > best_sim:
                best_sim  = sim
                best_sent = str(label)

        _crash(f"[SIM CHECK] Best match: '{best_sent}' at {best_sim:.3f} (threshold=0.75)")

        if best_sim >= 0.75 and best_sent is not None:
            return best_sent, best_sim

    except Exception as e:
        _crash(f"model_predicts_as error: {e}")
    return None, 0.0


class FeatureExtractor:
    @staticmethod
    def extract_frame(landmarks):
        features = []
        wrist, mid_mcp = landmarks[0], landmarks[9]
        palm_size = np.sqrt((mid_mcp.x - wrist.x)**2 + (mid_mcp.y - wrist.y)**2) + 1e-6
        for lm in landmarks:
            features.extend([float((lm.x-wrist.x)/palm_size),
                              float((lm.y-wrist.y)/palm_size),
                              float((lm.z-wrist.z)/palm_size)])
        return np.array(features, dtype=np.float32)

    def extract_sequence(self, landmark_list):
        lms = list(landmark_list)
        while len(lms) < SEQUENCE_LENGTH: lms.append(lms[-1])
        lms = lms[-SEQUENCE_LENGTH:]
        return np.array([self.extract_frame(l) for l in lms], dtype=np.float32)


class DataCollector:
    def __init__(self):
        self.latest_result = None
        self.sequences, self.labels = [], []
        self.extractor = FeatureExtractor()
        opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=TASK_PATH),
            running_mode=RunningMode.LIVE_STREAM, num_hands=1,
            min_hand_detection_confidence=0.7,
            result_callback=lambda r, i, t: setattr(self, "latest_result", r),
        )
        self.detector = HandLandmarker.create_from_options(opts)

    def _load_existing(self):
        if not os.path.exists(SAVE_PATH):
            return [], []
        try:
            with open(SAVE_PATH, "rb") as f:
                old = pickle.load(f)
            return list(old.get("sequences", [])), [str(l) for l in old.get("labels", [])]
        except:
            return [], []

    def collect_sentence(self, sentence, num_samples=8):
        cap = cv2.VideoCapture(0)
        count, frame_buffer, last_ts, recording = 0, [], 0, False
        warn_msg, warn_until = "", 0.0
        print(f'\nCollecting: "{sentence}" — stay still 2 sec, then press R')

        ex_seqs, ex_labels = self._load_existing()
        all_seqs   = ex_seqs   + self.sequences
        all_labels = ex_labels + self.labels

        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)

            # RAW frame to MediaPipe
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ts = time.monotonic_ns() // 1_000_000
            if ts <= last_ts: ts = last_ts + 1
            last_ts = ts
            self.detector.detect_async(mp_img, ts)

            hand = None
            if self.latest_result and self.latest_result.hand_landmarks:
                hand = self.latest_result.hand_landmarks[0]
                if recording:
                    frame_buffer.append(hand)

            h, w = frame.shape[:2]

            # Draw landmarks
            if hand:
                for lm in hand:
                    cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 5, (0, 255, 80), -1)
                if recording:
                    cv2.circle(frame, (w-30, 30), 15, (0, 0, 220), -1)

            ov = frame.copy()
            if time.time() < warn_until:
                cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
                cv2.putText(ov, "GESTURE ALREADY IN USE!", (30, h//2 - 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                # Word-wrap warn_msg into two lines
                words = warn_msg.split()
                line1, line2 = "", ""
                for word in words:
                    test = (line1 + " " + word).strip()
                    if len(test) <= 55:
                        line1 = test
                    else:
                        line2 = (line2 + " " + word).strip()
                cv2.putText(ov, line1, (30, h//2 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 180, 255), 2)
                if line2:
                    cv2.putText(ov, line2, (30, h//2 + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 180, 255), 2)
                cv2.putText(ov, "Try a completely different hand shape.", (30, h//2 + 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
            else:
                cv2.rectangle(ov, (0, 0), (w, 150), (20, 20, 20), -1)
                cv2.putText(ov, f'"{sentence}"', (15, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(ov, f"Sample {count}/{num_samples}", (15, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
                status = f"Recording... {len(frame_buffer)} frames" if recording else "Press R to record"
                color  = (0, 0, 255) if recording else (0, 255, 0)
                cv2.putText(ov, status, (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                if recording and len(frame_buffer) >= 15:
                    cv2.putText(ov, "Press SPACE to save", (15, h-15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
            cv2.imshow("Gesture Collection — SignAR", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r") and not recording and time.time() >= warn_until:
                recording, frame_buffer = True, []
                print("  Recording started...")
            elif key == ord(" ") and recording and len(frame_buffer) >= 15:
                try:
                    new_seq = self.extractor.extract_sequence(frame_buffer)

                    # ── Check: cosine similarity vs all saved pkl samples ──
                    already_sent, already_conf = model_predicts_as(new_seq, sentence)

                    if already_sent:
                        conf_str   = f" ({already_conf:.0%} similar)" if already_conf else ""
                        warn_msg   = f'Gesture already allocated to "{already_sent}"{conf_str} — Please choose a different gesture!'
                        warn_until = time.time() + 4.0
                        print(f"  BLOCKED — gesture belongs to '{already_sent}'{conf_str}")
                    else:
                        self.sequences.append(new_seq)
                        self.labels.append(sentence)
                        all_seqs.append(new_seq)
                        all_labels.append(sentence)
                        count += 1
                        print(f"  Saved sample {count}/{num_samples}")
                    recording, frame_buffer = False, []
                except Exception as e:
                    print(f"  Error: {e}")
                    recording, frame_buffer = False, []
            elif key == ord("q"):
                print(f"  Skipped ({count} saved)")
                break

        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    def save(self):
        if not self.sequences:
            print("No data to save.")
            return
        existing_seqs, existing_labels, existing_sents = [], [], []
        if os.path.exists(SAVE_PATH):
            try:
                with open(SAVE_PATH, "rb") as f:
                    old = pickle.load(f)
                existing_seqs   = list(old.get("sequences", []))
                existing_labels = [str(l) for l in old.get("labels", [])]
                existing_sents  = [str(s) for s in old.get("sentences", [])]
            except:
                pass
        all_seqs   = existing_seqs + self.sequences
        all_labels = existing_labels + self.labels
        merged     = list(existing_sents)
        for s in CUSTOM_SENTENCES:
            if s not in merged:
                merged.append(s)
        with open(SAVE_PATH, "wb") as f:
            pickle.dump({
                "sequences": np.array(all_seqs, dtype=np.float32),
                "labels":    np.array(all_labels),
                "sentences": merged,
            }, f)
        print(f"\nSaved {len(all_seqs)} total samples to {SAVE_PATH}")


collector = DataCollector()
for sentence in CUSTOM_SENTENCES:
    collector.collect_sentence(sentence, 15)
collector.save()
print("\nCollection complete! You can now train the model.")