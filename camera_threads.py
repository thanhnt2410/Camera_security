
import cv2
import queue
import time
import numpy as np
from datetime import datetime
from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker
from config import CONFIG, DEFAULT_ROI
from scipy.spatial.distance import cosine
from typing import Optional, List, Tuple, Dict
from fcm_sender import send_fcm
from sort_tracker import SORTTracker
import base64

# Computer Vision imports
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] ultralytics not installed. Camera 1 detection disabled.")

try:
    import insightface
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("[WARNING] insightface not installed. Camera 2 recognition disabled.")

try:
    from pymongo import MongoClient
    import pymongo
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False
    print("[WARNING] pymongo not installed. Database disabled.")


class AlertStorage:
    @staticmethod
    def save_alert(frame, event_type, confidence):
        if not MONGO_AVAILABLE:
            return
        try:
            small = cv2.resize(frame, (960, 540))
            _, buffer = cv2.imencode(
                ".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70]
            )
            img_base64 = base64.b64encode(buffer).decode("utf-8")

            client = MongoClient(CONFIG["mongo_uri"])
            db = client[CONFIG["mongo_db"]]
            collection = db["alerts"]
            collection.insert_one({
                "event": event_type,
                "confidence": float(confidence),
                "timestamp": datetime.now(),
                "image": img_base64
            })

            # Giữ tối đa 100 ảnh
            count = collection.count_documents({})
            if count > 100:
                oldest = collection.find().sort("timestamp", 1).limit(1)
                for doc in oldest:
                    collection.delete_one({"_id": doc["_id"]})

            client.close()
            print(f"[ALERT SAVED] {event_type}")
        except Exception as e:
            print("[SAVE ALERT ERROR]", e)


# ─────────────────────────────────────────────────────────────────────────────
# FRAME GRABBER THREAD
# ─────────────────────────────────────────────────────────────────────────────
class FrameGrabberThread(QThread):
    connection_status = pyqtSignal(bool, str)

    def __init__(self, stream_url: str, queue_size: int = 2, cam_id: int = 0):
        super().__init__()
        self.stream_url = stream_url
        self.frame_queue = queue.Queue(maxsize=queue_size)
        self.cam_id = cam_id
        self._running = False
        self._cap = None

    def run(self):
        self._running = True
        while self._running:
            self._connect_and_read()
            if self._running:
                self.connection_status.emit(
                    False,
                    f"Cam {self.cam_id}: Reconnecting in {CONFIG['reconnect_delay']}s..."
                )
                time.sleep(CONFIG["reconnect_delay"])
        if self._cap:
            self._cap.release()

    def _connect_and_read(self):
        try:
            url = self.stream_url
            if "rtsp://" in url:
                url += "?rtsp_transport=tcp&stimeout=2000000"

            self._cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not self._cap.isOpened():
                self.connection_status.emit(False, f"Cam {self.cam_id}: Failed")
                return

            self.connection_status.emit(True, f"Cam {self.cam_id}: Connected")

            while self._running:
                ret, frame = self._cap.read()
                if not self._running:
                    break
                if not ret:
                    break

                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except Exception:
                        pass
                self.frame_queue.put(frame)

        finally:
            if self._cap:
                self._cap.release()

    def get_frame(self) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self._running = False
        self.quit()


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA 1: INTRUSION DETECTION THREAD
# ─────────────────────────────────────────────────────────────────────────────
class IntrusionDetectionThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    intrusion_alert = pyqtSignal(str)
    stats_update = pyqtSignal(int, int)

    def __init__(self, grabber: FrameGrabberThread):
        super().__init__()
        self.grabber = grabber
        self._running = False
        self.roi_points = DEFAULT_ROI.copy()
        self.model = None
        self._load_model()

        self._tracker = SORTTracker(
            max_age=30,
            min_hits=3,
            iou_threshold=0.3
        )

        # ✅ FIX: Dùng set thay dict – chỉ lưu track_id đã alert, không cần timestamp.
        # SORT không tái sử dụng track_id trong cùng một session nên không cần cleanup.
        self._alerted_ids: set = set()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            return
        try:
            self.model = YOLO(CONFIG["yolo_model"])
            if CONFIG["device"] == "cuda":
                import torch
                if torch.cuda.is_available():
                    print(f"[Cam1] YOLOv8 loaded on GPU: {torch.cuda.get_device_name(0)}")
                else:
                    print("[Cam1] CUDA not available, using CPU")
        except Exception as e:
            print(f"[Cam1] Failed to load YOLO: {e}")
            self.model = None

    def set_roi(self, points: List[Tuple[float, float]]):
        self.roi_points = points

    def _roi_to_pixels(self, frame_shape: Tuple) -> np.ndarray:
        h, w = frame_shape[:2]
        return np.array(
            [(int(x * w), int(y * h)) for x, y in self.roi_points],
            dtype=np.int32
        )

    def _is_inside_roi(self, bbox: Tuple, roi_pixels: np.ndarray) -> bool:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return cv2.pointPolygonTest(roi_pixels, (float(cx), float(cy)), False) >= 0

    def run(self):
        self._running = True
        while self._running:
            frame = self.grabber.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            annotated = frame.copy()
            roi_pixels = self._roi_to_pixels(frame.shape)

            # Vẽ ROI Zone
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [roi_pixels], (0, 255, 100, 40))
            cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)
            cv2.polylines(annotated, [roi_pixels], True, (0, 255, 100), 2)
            cv2.putText(annotated, "DETECTION ZONE",
                        (roi_pixels[0][0], roi_pixels[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)

            total_persons = 0
            intruders = 0

            if self.model is not None:
                try:
                    results = self.model(
                        frame,
                        conf=CONFIG["yolo_conf"],
                        classes=[0],
                        device=CONFIG["device"],
                        verbose=False
                    )

                    yolo_detections = []

                    for result in results:
                        boxes = result.boxes
                        if boxes is None:
                            continue
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            conf = float(box.conf[0])
                            yolo_detections.append((x1, y1, x2, y2, conf))

                    if len(yolo_detections) > 0:
                        dets_np = np.array([d[:4] for d in yolo_detections], dtype=np.float32)
                    else:
                        dets_np = np.empty((0, 4), dtype=np.float32)

                    tracks = self._tracker.update(dets_np)

                    for track in tracks:
                        tx1, ty1, tx2, ty2, tid_float = track
                        tid = int(tid_float)
                        tx1, ty1, tx2, ty2 = int(tx1), int(ty1), int(tx2), int(ty2)
                        total_persons += 1

                        # Ánh xạ confidence từ YOLO sang track bằng IoU
                        track_conf = 0.0
                        best_iou = 0.3
                        for dx1, dy1, dx2, dy2, dconf in yolo_detections:
                            ix1, iy1 = max(tx1, dx1), max(ty1, dy1)
                            ix2, iy2 = min(tx2, dx2), min(ty2, dy2)
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            if inter > 0:
                                area_t = (tx2 - tx1) * (ty2 - ty1)
                                area_d = (dx2 - dx1) * (dy2 - dy1)
                                iou = inter / float(area_t + area_d - inter + 1e-6)
                                if iou > best_iou:
                                    best_iou = iou
                                    track_conf = dconf

                        inside = self._is_inside_roi((tx1, ty1, tx2, ty2), roi_pixels)

                        if inside:
                            intruders += 1
                            color = (0, 0, 255)
                            label = f"INTRUDER #{tid} ({track_conf:.2f})"

                            # ✅ FIX: Chỉ gửi FCM đúng 1 lần cho mỗi track_id.
                            # Sau khi add vào set, mọi frame tiếp theo của cùng ID đều bị skip.
                            if tid not in self._alerted_ids:
                                self._alerted_ids.add(tid)
                                self.intrusion_alert.emit(
                                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                                    f"INTRUSION DETECTED! Track #{tid}, Conf: {track_conf:.2f}"
                                )
                                AlertStorage.save_alert(annotated, "intrusion", track_conf)
                                send_fcm(
                                    "⚠️ CẢNH BÁO XÂM NHẬP",
                                    f"Camera 1 phát hiện người lạ (ID: #{tid})"
                                )
                        else:
                            color = (0, 255, 0)
                            label = f"Person #{tid} ({track_conf:.2f})"

                        cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), color, 4)
                        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(annotated, (tx1, ty1 - lh - 6), (tx1 + lw, ty1), color, 3)
                        cv2.putText(annotated, label, (tx1, ty1 - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

                except Exception as e:
                    cv2.putText(annotated, f"Detection Error: {str(e)[:40]}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(annotated, ts, (8, annotated.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(annotated, f"Persons: {total_persons} | Intruders: {intruders}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            self.frame_ready.emit(annotated)
            self.stats_update.emit(total_persons, intruders)

    def stop(self):
        self._running = False
        if hasattr(self, '_tracker'):
            self._tracker.reset()
        self.quit()
        self.wait(2000)


# ─────────────────────────────────────────────────────────────────────────────
# TRACK RECORD – lưu thông tin mỗi track
# ─────────────────────────────────────────────────────────────────────────────
class TrackRecord:
    """
    Lưu trạng thái nhận diện của một track_id.

    Vòng đời:
      PENDING  → chưa nhận diện đủ vote
      KNOWN    → đã xác nhận tên (vote đủ)
      UNKNOWN  → đã xác nhận là người lạ
    """
    CONFIRM_VOTES = 5
    FACE_LOST_TTL = 60  # ~2s ở 30fps

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.state = "PENDING"
        self.confirmed_name = ""
        self.best_similarity = 0.0

        self._votes: Dict[str, int] = {}
        self._vote_total = 0

        self.frames_without_face = 0

        # ✅ FIX: Thay last_alert_time bằng flag boolean.
        # FCM chỉ gửi 1 lần duy nhất, reset khi reset_identity() được gọi
        # (tức là mặt biến mất quá FACE_LOST_TTL frame – người thực sự mới).
        self.fcm_sent: bool = False

        self.hits_total = 0
        self.hits_logged_at = -1

    # def add_vote(self, name: str, similarity: float):
    #     self._votes[name] = self._votes.get(name, 0) + 1
    #     self._vote_total += 1
    #     self.hits_total += 1
    #     if similarity > self.best_similarity:
    #         self.best_similarity = similarity

    #     if self.state == "PENDING":
    #         top_name, top_count = max(self._votes.items(), key=lambda x: x[1])
    #         if top_count >= self.CONFIRM_VOTES:
    #             self.confirmed_name = top_name
    #             self.state = "KNOWN" if top_name != "Unknown" else "UNKNOWN"
    def add_vote(self, name: str, similarity: float):
        self._votes[name] = self._votes.get(name, 0) + 1
        self._vote_total += 1
        self.hits_total += 1
        
        if similarity > self.best_similarity:
            self.best_similarity = similarity

        # Lấy tên có số phiếu cao nhất hiện tại
        top_name, top_count = max(self._votes.items(), key=lambda x: x[1])

        # LOGIC MỚI: 
        # 1. Nếu tìm thấy tên thật (khác Unknown) và đủ vote -> Chuyển sang KNOWN ngay
        if top_name != "Unknown" and top_count >= self.CONFIRM_VOTES:
            self.confirmed_name = top_name
            self.state = "KNOWN"
        
        # 2. Nếu chỉ có Unknown đủ vote nhưng chưa từng xác nhận được KNOWN trước đó
        elif self.state == "PENDING" and top_name == "Unknown" and top_count >= self.CONFIRM_VOTES:
            self.state = "UNKNOWN"
            self.confirmed_name = "Unknown"
            
        # 3. Nếu đang là UNKNOWN mà bỗng nhiên có một tên cụ thể vượt qua số vote của Unknown
        # hoặc đủ tin cậy, ta cho phép chuyển từ UNKNOWN -> KNOWN
        elif self.state == "UNKNOWN" and top_name != "Unknown" and top_count >= self.CONFIRM_VOTES:
            self.state = "KNOWN"
            self.confirmed_name = top_name

    def mark_face_seen(self):
        self.frames_without_face = 0

    def mark_face_lost(self):
        self.frames_without_face += 1

    def should_reset_identity(self) -> bool:
        return self.frames_without_face > self.FACE_LOST_TTL

    def reset_identity(self):
        self.state = "PENDING"
        self.confirmed_name = ""
        self.best_similarity = 0.0
        self._votes = {}
        self._vote_total = 0
        self.frames_without_face = 0
        self.hits_total = 0
        self.hits_logged_at = -1
        # ✅ Reset flag để người mới vào cùng track_id có thể gửi FCM lại
        self.fcm_sent = False


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA 2: FACE RECOGNITION THREAD
# ─────────────────────────────────────────────────────────────────────────────
class FaceRecognitionThread(QThread):
    """
    Processes frames from Camera 2:
    - SORT tracker: giữ track_id ổn định qua nhiều frame
    - InsightFace: nhận diện khuôn mặt khi thấy mặt
    - Vote-based confirmation: tránh nhận sai do 1 frame lỗi
    - Khi mất mặt (quay đi): dùng tên đã xác nhận từ track_id → KHÔNG log Unknown
    """
    frame_ready = pyqtSignal(np.ndarray)
    recognition_event = pyqtSignal(str)
    stats_update = pyqtSignal(int, int)

    RECOGNITION_INTERVAL = 1

    def __init__(self, grabber: FrameGrabberThread):
        super().__init__()
        self.grabber = grabber
        self._running = False
        self.threshold = CONFIG["face_threshold"]
        self.face_app = None
        self.db_embeddings = []
        self._db_mutex = QMutex()

        self._tracker = SORTTracker(
            max_age=10,
            min_hits=2,
            iou_threshold=0.15
        )

        self._track_records: Dict[int, TrackRecord] = {}

        self._frame_count = 0
        self._last_faces = []

        self._load_models()
        self._connect_db()

    # ── Init ────────────────────────────────────────────────────────────────

    def _load_models(self):
        if not INSIGHTFACE_AVAILABLE:
            return
        try:
            self.face_app = FaceAnalysis(
                name="buffalo_l",
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.face_app.prepare(
                ctx_id=CONFIG["insightface_ctx"],
                det_size=(640, 640)
            )
            print("[Cam2] InsightFace loaded on GPU (buffalo_l model)")
        except Exception as e:
            print(f"[Cam2] Failed to load InsightFace: {e}")
            self.face_app = None

    def _connect_db(self):
        if not MONGO_AVAILABLE:
            return
        try:
            client = MongoClient(CONFIG["mongo_uri"], serverSelectionTimeoutMS=3000)
            db = client[CONFIG["mongo_db"]]
            collection = db[CONFIG["mongo_collection"]]
            docs = list(collection.find({}, {"name": 1, "embedding": 1, "user_id": 1}))
            with QMutexLocker(self._db_mutex):
                self.db_embeddings = [
                    {
                        "name": d.get("name", "Unknown"),
                        "user_id": d.get("user_id", ""),
                        "embedding": np.array(d["embedding"], dtype=np.float32)
                    }
                    for d in docs if "embedding" in d
                ]
            print(f"[Cam2] Loaded {len(self.db_embeddings)} face embeddings from MongoDB")
            client.close()
        except Exception as e:
            print(f"[Cam2] MongoDB connection failed: {e}")

    def refresh_database(self):
        self._connect_db()

    def set_threshold(self, value: float):
        self.threshold = value

    # ── Face matching ────────────────────────────────────────────────────────

    def _match_face(self, embedding: np.ndarray) -> Tuple[str, float]:
        best_name = "Unknown"
        best_score = 0.0
        with QMutexLocker(self._db_mutex):
            for entry in self.db_embeddings:
                dist = cosine(embedding, entry["embedding"])
                similarity = 1.0 - dist
                if similarity > best_score:
                    best_score = similarity
                    best_name = entry["name"]
        if best_score >= self.threshold:
            return best_name, best_score
        return "Unknown", best_score

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_or_create_record(self, track_id: int) -> TrackRecord:
        if track_id not in self._track_records:
            self._track_records[track_id] = TrackRecord(track_id)
        return self._track_records[track_id]

    def _cleanup_old_records(self, active_ids: set):
        dead = [tid for tid in self._track_records if tid not in active_ids]
        for tid in dead:
            del self._track_records[tid]

    def _associate_faces_to_tracks(
        self,
        tracks: np.ndarray,
        faces,
    ) -> Dict[int, object]:
        result: Dict[int, object] = {}
        if len(faces) == 0 or len(tracks) == 0:
            return result

        for track in tracks:
            tx1, ty1, tx2, ty2, tid = track
            best_iou = 0.3
            best_face = None

            for face in faces:
                fx1, fy1, fx2, fy2 = face.bbox.astype(int)
                ix1 = max(tx1, fx1); iy1 = max(ty1, fy1)
                ix2 = min(tx2, fx2); iy2 = min(ty2, fy2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter == 0:
                    continue
                a_track = (tx2 - tx1) * (ty2 - ty1)
                a_face  = (fx2 - fx1) * (fy2 - fy1)
                iou = inter / (a_track + a_face - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_face = face

            if best_face is not None:
                result[int(tid)] = best_face

        return result

    # ── Main loop ────────────────────────────────────────────────────────────

    # def run(self):
    #     self._running = True
    #     self._frame_count = 0

    #     while self._running:
    #         frame = self.grabber.get_frame()
    #         if frame is None:
    #             time.sleep(0.01)
    #             continue

    #         self._frame_count += 1
    #         annotated = frame.copy()
    #         faces_detected = 0
    #         recognized = 0

    #         if self.face_app is None:
    #             self.frame_ready.emit(annotated)
    #             self.stats_update.emit(0, 0)
    #             continue

    #         try:
    #             # ── 1. Chạy InsightFace mỗi RECOGNITION_INTERVAL frame ──────
    #             if self._frame_count % self.RECOGNITION_INTERVAL == 0:
    #                 self._last_faces = self.face_app.get(frame)

    #             current_faces = self._last_faces
    #             faces_detected = len(current_faces)

    #             # ── 2. Chuẩn bị detection boxes cho SORT tracker ─────────────
    #             if faces_detected > 0:
    #                 dets = np.array(
    #                     [face.bbox for face in current_faces],
    #                     dtype=np.float32
    #                 )
    #             else:
    #                 dets = np.empty((0, 4), dtype=np.float32)

    #             # ── 3. Cập nhật tracker ──────────────────────────────────────
    #             tracks = self._tracker.update(dets)

    #             active_track_ids = set()
    #             if len(tracks) > 0:
    #                 active_track_ids = {int(t[4]) for t in tracks}

    #             # ── 4. Ghép face object với track ────────────────────────────
    #             face_by_track = self._associate_faces_to_tracks(tracks, current_faces)

    #             # ── 5. Cập nhật TrackRecord & vẽ lên frame ───────────────────
    #             for track in tracks:
    #                 tx1, ty1, tx2, ty2, tid_f = track
    #                 tid = int(tid_f)
    #                 tx1, ty1, tx2, ty2 = int(tx1), int(ty1), int(tx2), int(ty2)

    #                 record = self._get_or_create_record(tid)

    #                 if tid in face_by_track:
    #                     face = face_by_track[tid]
    #                     record.mark_face_seen()

    #                     # 🚀 VỊ TRÍ THÊM MỚI: Kiểm tra chất lượng ảnh/khoảng cách
    #                     quality_ok = self.is_high_quality(face, min_face_size=110)

    #                     if quality_ok and record.state != "KNOWN":
    #                         # Chỉ khi đủ gần và rõ mới tiến hành bầu chọn danh tính
    #                         raw_name, sim = self._match_face(face.embedding)
    #                         record.add_vote(raw_name, sim)
    #                 # if record.state != "KNOWN":
    #                 #     raw_name, sim = self._match_face(face.embedding)
    #                 #     record.add_vote(raw_name, sim)

    #                     if hasattr(face, 'kps') and face.kps is not None:
    #                         box_color_kps = (0, 255, 150) if record.state == "KNOWN" else (0, 165, 255)
    #                         for kp in face.kps.astype(int):
    #                             cv2.circle(annotated, tuple(kp), 2, box_color_kps, -1)

    #                 else:
    #                     record.mark_face_lost()
    #                     if record.should_reset_identity():
    #                         record.reset_identity()

    #                 # ── Xác định màu & label dựa trên state ─────────────────
    #                 if record.state == "KNOWN":
    #                     box_color = (0, 255, 150)
    #                     label = f"{record.confirmed_name} ({record.best_similarity:.2f})"
    #                     recognized += 1

    #                 elif record.state == "UNKNOWN":
    #                     box_color = (0, 165, 255)
    #                     if not quality_ok:
    #                         label = "Waiting (Too far)"
    #                     else:
    #                         votes = sum(record._votes.values())
    #                         label = f"Verifying... {votes}/{TrackRecord.CONFIRM_VOTES}"

    #                     # ✅ FIX: Chỉ gửi FCM 1 lần duy nhất cho mỗi track_id.
    #                     # record.fcm_sent được reset khi reset_identity() được gọi
    #                     # (mặt biến mất > FACE_LOST_TTL frame), cho phép người mới
    #                     # vào cùng track_id kích hoạt lại cảnh báo.
    #                     if not record.fcm_sent and record.frames_without_face == 0:
    #                         record.fcm_sent = True
    #                         AlertStorage.save_alert(annotated, "unknown_face", record.best_similarity)
    #                         send_fcm(
    #                             "⚠️ NGƯỜI LẠ PHÁT HIỆN",
    #                             f"Camera 2 phát hiện khuôn mặt chưa đăng ký ({record.best_similarity:.2f})"
    #                         )

    #                 else:
    #                     # PENDING
    #                     box_color = (180, 180, 0)
    #                     votes_done = sum(record._votes.values())
    #                     label = f"Verifying... {votes_done}/{TrackRecord.CONFIRM_VOTES}"

    #                 # ── Vẽ bbox track ────────────────────────────────────────
    #                 cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), box_color, 4)

    #                 cv2.putText(annotated, f"#{tid}", (tx2 - 30, ty1 - 5),
    #                             cv2.FONT_HERSHEY_SIMPLEX, 2, box_color, 2)

    #                 (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    #                 cv2.rectangle(annotated, (tx1, ty2 + 2), (tx1 + lw + 4, ty2 + lh + 10), box_color, 2)
    #                 cv2.putText(annotated, label, (tx1 + 2, ty2 + lh + 6),
    #                             cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 2)

    #             # ── 6. Log recognition event ─────────────────────────────────
    #             for tid, record in self._track_records.items():
    #                 if (record.state == "KNOWN" and
    #                         record.frames_without_face == 0 and
    #                         record.hits_logged_at != record.hits_total):
    #                     self.recognition_event.emit(
    #                         f"[{datetime.now().strftime('%H:%M:%S')}] "
    #                         f"Đã nhận diện: {record.confirmed_name} "
    #                         f"(track #{tid}, sim={record.best_similarity:.3f})"
    #                     )
    #                     record.hits_logged_at = record.hits_total

    #             # ── 7. Dọn TrackRecord cũ ────────────────────────────────────
    #             self._cleanup_old_records(active_track_ids)

    #         except Exception as e:
    #             cv2.putText(annotated, f"FaceRec Error: {str(e)[:50]}",
    #                         (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)

    #         # ── Overlay thông tin ─────────────────────────────────────────
    #         ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    #         cv2.putText(annotated, ts, (8, annotated.shape[0] - 8),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 2, (200, 200, 200), 2)
    #         cv2.putText(
    #             annotated,
    #             f"Faces: {faces_detected} | Recognized: {recognized} | "
    #             f"Tracks: {len(active_track_ids)} | DB: {len(self.db_embeddings)}",
    #             (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2
    #         )
    #         cv2.putText(annotated, f"Threshold: {self.threshold:.2f}",
    #                     (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 2, (180, 180, 255), 2)

    #         self.frame_ready.emit(annotated)
    #         self.stats_update.emit(faces_detected, recognized)
    def run(self):
        self._running = True
        self._frame_count = 0

        while self._running:
            frame = self.grabber.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            self._frame_count += 1
            annotated = frame.copy()
            faces_detected = 0
            recognized = 0

            if self.face_app is None:
                self.frame_ready.emit(annotated)
                self.stats_update.emit(0, 0)
                continue

            try:
                # ── 1. Detect mặt mỗi interval ──
                if self._frame_count % self.RECOGNITION_INTERVAL == 0:
                    self._last_faces = self.face_app.get(frame)

                current_faces = self._last_faces
                faces_detected = len(current_faces)

                # ── 2. Chuẩn bị cho Tracker ──
                if faces_detected > 0:
                    dets = np.array([face.bbox for face in current_faces], dtype=np.float32)
                else:
                    dets = np.empty((0, 4), dtype=np.float32)

                # ── 3. Cập nhật Tracker ──
                tracks = self._tracker.update(dets)
                active_track_ids = {int(t[4]) for t in tracks} if len(tracks) > 0 else set()
                face_by_track = self._associate_faces_to_tracks(tracks, current_faces)

                # ── 4. Xử lý từng Track ──
                for track in tracks:
                    tx1, ty1, tx2, ty2, tid_f = track
                    tid = int(tid_f)
                    tx1, ty1, tx2, ty2 = int(tx1), int(ty1), int(tx2), int(ty2)
                    record = self._get_or_create_record(tid)

                    quality_ok = False # Mặc định là False

                    if tid in face_by_track:
                        face = face_by_track[tid]
                        record.mark_face_seen()
                        
                        # KIỂM TRA CHẤT LƯỢNG/KHOẢNG CÁCH
                        quality_ok = self.is_high_quality(face, min_face_size=110)

                        if quality_ok and record.state != "KNOWN":
                            # Chỉ thực hiện nhận diện khi mặt đủ lớn và chưa xác định được danh tính
                            raw_name, sim = self._match_face(face.embedding)
                            record.add_vote(raw_name, sim)

                        # Vẽ Landmark (Keypoints)
                        if hasattr(face, 'kps') and face.kps is not None:
                            kp_color = (0, 255, 150) if record.state == "KNOWN" else (0, 165, 255)
                            for kp in face.kps.astype(int):
                                cv2.circle(annotated, tuple(kp), 2, kp_color, -1)
                    else:
                        # Không thấy mặt trong track này
                        record.mark_face_lost()
                        if record.should_reset_identity():
                            record.reset_identity()

                    # ── 5. Xác định hiển thị dựa trên State ──
                    if record.state == "KNOWN":
                        box_color = (0, 255, 150) # Xanh lá (Quen)
                        label = f"{record.confirmed_name} ({record.best_similarity:.2f})"
                        recognized += 1
                    elif record.state == "UNKNOWN":
                        box_color = (0, 165, 255) # Cam (Lạ)
                        label = f"UNKNOWN #{tid}"
                        
                        # Gửi cảnh báo FCM (chỉ 1 lần)
                        if not record.fcm_sent:
                            record.fcm_sent = True
                            AlertStorage.save_alert(annotated, "unknown_face", record.best_similarity)
                            send_fcm("⚠️ NGƯỜI LẠ", f"Phát hiện khuôn mặt chưa đăng ký (ID: {tid})")
                    else:
                        # PENDING - Đang chờ đủ dữ liệu hoặc đang ở xa
                        box_color = (180, 180, 0)
                        if not quality_ok:
                            label = "Waiting (Too far)"
                        else:
                            votes = sum(record._votes.values())
                            label = f"Verifying... {votes}/{TrackRecord.CONFIRM_VOTES}"

                    # ── 6. Vẽ Bounding Box và Label ──
                    cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), box_color, 6)
                    cv2.putText(annotated, f"#{tid}", (tx2 - 40, ty1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 2, box_color, 3)
                    
                    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated, (tx1, ty2), (tx1 + lw + 10, ty2 + lh + 15), box_color, -1)
                    cv2.putText(annotated, label, (tx1 + 5, ty2 + lh + 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 3)

                # ── 7. Logic sự kiện & Dọn dẹp ──
                for tid, rec in self._track_records.items():
                    if rec.state == "KNOWN" and rec.frames_without_face == 0 and rec.hits_logged_at != rec.hits_total:
                        self.recognition_event.emit(f"[{datetime.now().strftime('%H:%M:%S')}] {rec.confirmed_name}")
                        rec.hits_logged_at = rec.hits_total

                self._cleanup_old_records(active_track_ids)

            except Exception as e:
                print(f"Error: {e}")

            # Gửi frame ra GUI
            self.frame_ready.emit(annotated)
            self.stats_update.emit(faces_detected, recognized)

    def stop(self):
        self._running = False
        self._tracker.reset()
        self.quit()
        self.wait(2000)
    def is_high_quality(self, face, min_face_size=100):
        """
        Kiểm tra khuôn mặt có đủ tiêu chuẩn để nhận diện hay không.
        - face: Object face từ InsightFace (có chứa bbox, det_score, kps)
        - min_face_size: Kích thước pixel tối thiểu (ngang hoặc dọc)
        """
        # 1. Kiểm tra kích thước (Quan trọng nhất để lọc người ở xa)
        bbox = face.bbox.astype(int)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        if w < min_face_size or h < min_face_size:
            return False, "Too far"

        # 2. Kiểm tra độ tin cậy của việc phát hiện mặt
        if face.det_score < 0.65:
            return False, "Low confidence"

        # 3. (Tùy chọn) Kiểm tra độ nghiêng mặt dựa trên Landmark (kps)
        # Nếu mặt quay quá nghiêng (> 45 độ), nhận diện thường sai
        # Bạn có thể bỏ qua bước này nếu muốn nhận diện cả khi nhìn nghiêng
        
        return True, "Good"