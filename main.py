import sys
import numpy as np
from datetime import datetime
from typing import Optional
 
import cv2
 
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QLineEdit, QGroupBox, QSlider, QStatusBar,
    QTextEdit, QSplitter, QMessageBox, QDialog, QProgressBar, QFrame
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont
 
# Import từ các file module của bạn
from config import CONFIG, DEFAULT_ROI
from widgets import VideoWidget, ROIDialog
from camera_threads import FrameGrabberThread, IntrusionDetectionThread, FaceRecognitionThread
from db_manager import FaceExtractor, enroll_from_embedding

# ─────────────────────────────────────────────────────────────────────────────
# WORKER THREAD – tránh block UI khi extract embedding
# ─────────────────────────────────────────────────────────────────────────────
class EnrollWorker(QThread):
    """
    Chạy FaceExtractor.extract_from_frame() trong thread riêng,
    tránh làm đơ UI khi model nặng đang chạy.
    """
    finished = pyqtSignal(object)   # embedding (np.ndarray) hoặc None
 
    def __init__(self, frame: np.ndarray):
        super().__init__()
        self.frame = frame
 
    def run(self):
        try:
            extractor = FaceExtractor()
            embedding, _ = extractor.extract_from_frame(self.frame)
            self.finished.emit(embedding)
        except Exception as e:
            print(f"[EnrollWorker] Error: {e}")
            self.finished.emit(None)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# ENROLL DIALOG – hiển thị camera live, chụp N ảnh rồi lưu DB
# ─────────────────────────────────────────────────────────────────────────────
class EnrollDialog(QDialog):
    """
    Dialog tích hợp webcam live preview trong Qt.
    Người dùng bấm "📸 Chụp" để lấy mẫu (mặc định 5 lần).
    Sau khi đủ mẫu, tự động tính embedding trung bình và lưu DB.
    """
    NUM_SAMPLES = 5
 
    def __init__(self, name: str, cam_index: int = 0, parent=None):
        super().__init__(parent)
        self.name = name
        self.cam_index = cam_index
        self.embeddings: list[np.ndarray] = []
        self.current_faces = []
        self.current_frame: Optional[np.ndarray] = None
        self._worker: Optional[EnrollWorker] = None
 
        self.setWindowTitle(f"📸 Enroll khuôn mặt – {name}")
        self.setMinimumSize(700, 560)
        self.setModal(True)
        self._apply_style()
        self._build_ui()
 
        # Camera capture timer
        self.cap = cv2.VideoCapture(self.cam_index)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)  # ~33 fps
 
        # FaceExtractor cho live preview (phát hiện bbox, không lưu)
        try:
            self._extractor = FaceExtractor()
            self._extractor_ready = True
        except Exception as e:
            print(f"[EnrollDialog] FaceExtractor init failed: {e}")
            self._extractor_ready = False
 
    # ── UI ──────────────────────────────────────────────────────────────────
 
    def _apply_style(self):
        self.setStyleSheet("""
            QDialog {
                background-color: #0d1117;
                color: #c9d1d9;
                font-family: 'Segoe UI', sans-serif;
            }
            QLabel {
                color: #c9d1d9;
            }
            QLabel#title_label {
                color: #58a6ff;
                font-size: 15px;
                font-weight: bold;
            }
            QLabel#hint_label {
                color: #8b949e;
                font-size: 11px;
            }
            QLabel#status_label {
                font-size: 12px;
                padding: 4px 8px;
                border-radius: 4px;
            }
            QPushButton {
                background-color: #21262d;
                border: 1px solid #30363d;
                border-radius: 5px;
                padding: 7px 18px;
                color: #c9d1d9;
                font-size: 13px;
            }
            QPushButton:hover { background-color: #30363d; }
            QPushButton#btn_capture {
                background-color: #1a7f37;
                border-color: #2ea043;
                color: white;
                font-weight: bold;
                font-size: 14px;
                padding: 10px 24px;
            }
            QPushButton#btn_capture:hover { background-color: #2ea043; }
            QPushButton#btn_capture:disabled {
                background-color: #21262d;
                color: #484f58;
                border-color: #30363d;
            }
            QPushButton#btn_cancel {
                background-color: #da3633;
                border-color: #f85149;
                color: white;
            }
            QPushButton#btn_cancel:hover { background-color: #f85149; }
            QProgressBar {
                border: 1px solid #30363d;
                border-radius: 4px;
                background-color: #161b22;
                height: 14px;
                text-align: center;
                color: #c9d1d9;
                font-size: 11px;
            }
            QProgressBar::chunk {
                background-color: #1a7f37;
                border-radius: 3px;
            }
        """)
 
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
 
        # Title
        title = QLabel(f"🎭 Đăng ký khuôn mặt cho: {self.name}")
        title.setObjectName("title_label")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
 
        hint = QLabel(
            f"Nhìn thẳng vào camera → Bấm 📸 Chụp {self.NUM_SAMPLES} lần (các góc khác nhau)."
        )
        hint.setObjectName("hint_label")
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)
 
        # Video preview
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 420)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "background-color: #161b22; border: 1px solid #30363d; border-radius: 6px;"
        )
        self.video_label.setText("⏳ Đang mở camera...")
        layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
 
        # Progress
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, self.NUM_SAMPLES)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"0 / {self.NUM_SAMPLES} mẫu")
        prog_row.addWidget(self.progress_bar)
        layout.addLayout(prog_row)
 
        # Status
        self.status_label = QLabel("🔍 Đang tìm khuôn mặt...")
        self.status_label.setObjectName("status_label")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
 
        # Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
 
        self.btn_capture = QPushButton("📸  Chụp mẫu")
        self.btn_capture.setObjectName("btn_capture")
        self.btn_capture.setEnabled(False)
        self.btn_capture.clicked.connect(self._capture_sample)
 
        self.btn_cancel = QPushButton("✖  Hủy")
        self.btn_cancel.setObjectName("btn_cancel")
        self.btn_cancel.clicked.connect(self._on_cancel)
 
        btn_row.addStretch()
        btn_row.addWidget(self.btn_capture)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addStretch()
        layout.addLayout(btn_row)
 
    # ── CAMERA LOOP ──────────────────────────────────────────────────────────
 
    def _update_frame(self):
        if not self.cap or not self.cap.isOpened():
            return
 
        ret, frame = self.cap.read()
        if not ret:
            return
 
        self.current_frame = frame.copy()
 
        display = frame.copy()
 
        # Live face detection (dùng extractor nếu sẵn sàng)
        has_face = False
        if self._extractor_ready:
            try:
                _, faces = self._extractor.extract_from_frame(frame)
                self.current_faces = faces
                for face in faces:
                    bbox = face.bbox.astype(int)
                    color = (0, 230, 0)
                    cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                    score_text = f"{face.det_score:.2f}"
                    cv2.putText(display, score_text, (bbox[0], bbox[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                has_face = len(faces) > 0
            except Exception:
                pass
 
        # Overlay text
        count = len(self.embeddings)
        overlay_text = f"Mau: {count}/{self.NUM_SAMPLES}"
        cv2.putText(display, overlay_text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
 
        if has_face:
            self.btn_capture.setEnabled(count < self.NUM_SAMPLES)
            self._set_status("✅ Phát hiện khuôn mặt – sẵn sàng chụp", "#3fb950")
        else:
            self.btn_capture.setEnabled(False)
            self._set_status("🔍 Chưa thấy khuôn mặt, điều chỉnh vị trí...", "#f0883e")
 
        # Convert BGR → RGB → QPixmap
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            640, 420, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)
 
    # ── CAPTURE ──────────────────────────────────────────────────────────────
 
    def _capture_sample(self):
        if self.current_frame is None or not self.current_faces:
            return
 
        # Vô hiệu hoá nút trong lúc xử lý
        self.btn_capture.setEnabled(False)
        self._set_status("⚙️ Đang trích xuất embedding...", "#58a6ff")
 
        frame_copy = self.current_frame.copy()
        self._worker = EnrollWorker(frame_copy)
        self._worker.finished.connect(self._on_embedding_ready)
        self._worker.start()
 
    def _on_embedding_ready(self, embedding: Optional[np.ndarray]):
        if embedding is None:
            self._set_status("❌ Không trích xuất được embedding, thử lại!", "#f85149")
            self.btn_capture.setEnabled(True)
            return
 
        self.embeddings.append(embedding)
        count = len(self.embeddings)
        self.progress_bar.setValue(count)
        self.progress_bar.setFormat(f"{count} / {self.NUM_SAMPLES} mẫu")
 
        if count >= self.NUM_SAMPLES:
            self._finalize()
        else:
            self._set_status(
                f"✅ Đã chụp {count}/{self.NUM_SAMPLES} – tiếp tục thay đổi góc mặt",
                "#3fb950"
            )
            self.btn_capture.setEnabled(True)
 
    # ── FINALIZE ──────────────────────────────────────────────────────────────
 
    def _finalize(self):
        """Tính embedding trung bình, lưu DB, đóng dialog."""
        self.timer.stop()
        self.btn_capture.setEnabled(False)
        self._set_status("💾 Đang lưu vào cơ sở dữ liệu...", "#58a6ff")
 
        # Tính embedding trung bình + normalize
        avg_emb = np.mean(self.embeddings, axis=0)
        avg_emb = avg_emb / np.linalg.norm(avg_emb)
 
        uid = enroll_from_embedding(self.name, avg_emb)
 
        self._cleanup()
 
        if uid:
            QMessageBox.information(
                self,
                "✅ Đăng ký thành công",
                f"Đã thêm <b>{self.name}</b> vào hệ thống!<br>ID: <code>{uid}</code>"
            )
            self.accept()
        else:
            QMessageBox.critical(
                self,
                "❌ Lỗi",
                "Không thể lưu vào cơ sở dữ liệu. Kiểm tra kết nối MongoDB."
            )
            self.reject()
 
    # ── HELPERS ──────────────────────────────────────────────────────────────
 
    def _set_status(self, text: str, color: str):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {color}; font-size: 12px; padding: 4px 8px; border-radius: 4px;"
        )
 
    def _on_cancel(self):
        self._cleanup()
        self.reject()
 
    def _cleanup(self):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()
 
    def closeEvent(self, event):
        self._cleanup()
        super().closeEvent(event)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# ENROLL WIDGET – nằm trong left panel của MainWindow
# ─────────────────────────────────────────────────────────────────────────────
class EnrollWidget(QWidget):
    def __init__(self, main_window=None):
        super().__init__()
        self.main_window = main_window
        self.init_ui()
 
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
 
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Nhập tên người dùng...")
        layout.addWidget(self.name_input)
 
        self.enroll_btn = QPushButton("📸  Mở Camera & Đăng ký")
        self.enroll_btn.setStyleSheet("""
            QPushButton {
                background-color: #1f6feb;
                border: 1px solid #388bfd;
                border-radius: 5px;
                padding: 7px 14px;
                color: white;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #388bfd; }
            QPushButton:disabled { background-color: #21262d; color: #484f58; }
        """)
        self.enroll_btn.clicked.connect(self.enroll_user)
        layout.addWidget(self.enroll_btn)
 
    def enroll_user(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Lỗi", "Vui lòng nhập tên trước khi đăng ký.")
            return
 
        dlg = EnrollDialog(name=name, cam_index=0, parent=self)
        result = dlg.exec_()
 
        if result == QDialog.Accepted:
            self.name_input.clear()
            # Thông báo main window cập nhật DB nếu cần
            if self.main_window and hasattr(self.main_window, '_refresh_db'):
                self.main_window._refresh_db()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔐 Hệ Thống Giám Sát Camera An Ninh")
        self.setMinimumSize(1400, 850)
        self._apply_dark_theme()

        # Khởi tạo tham chiếu Thread
        self.grabber1: Optional[FrameGrabberThread] = None
        self.grabber2: Optional[FrameGrabberThread] = None
        self.detector1: Optional[IntrusionDetectionThread] = None
        self.recognizer2: Optional[FaceRecognitionThread] = None
        
        self._build_ui()
        self._connect_signals()

    def _apply_dark_theme(self):
        # Giữ nguyên style dark theme của bạn
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0d1117; color: #c9d1d9; font-family: 'Segoe UI', sans-serif; }
            QGroupBox { border: 1px solid #21262d; border-radius: 6px; margin-top: 10px; padding: 8px; font-weight: bold; color: #58a6ff; }
            QPushButton { background-color: #21262d; border: 1px solid #30363d; border-radius: 5px; padding: 6px 14px; color: #c9d1d9; }
            QPushButton#btn_connect { background-color: #1a7f37; border-color: #2ea043; color: white; font-weight: bold; }
            QPushButton#btn_disconnect { background-color: #da3633; border-color: #f85149; color: white; font-weight: bold; }
            QLineEdit { background-color: #161b22; border: 1px solid #30363d; border-radius: 4px; padding: 4px; color: #c9d1d9; }
            QTextEdit { background-color: #0d1117; border: 1px solid #21262d; color: #7ee787; font-family: 'Consolas', monospace; }
            QStatusBar { background-color: #161b22; }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        # ── BẢNG ĐIỀU KHIỂN BÊN TRÁI ──────────────────────────────────────────
        left_panel = QWidget()
        left_panel.setFixedWidth(300)
        left_layout = QVBoxLayout(left_panel)

        title = QLabel("🛡️ QUẢN LÝ AN NINH")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #58a6ff; margin-bottom: 10px;")
        title.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(title)

        # Cấu hình Camera 1
        g1 = QGroupBox("📹 Camera 1 – Phát hiện xâm nhập")
        g1l = QVBoxLayout(g1)
        
        g1l.addWidget(QLabel("Độ tin cậy YOLO:"))
        conf_row = QHBoxLayout()
        self.yolo_conf_slider = QSlider(Qt.Horizontal)
        self.yolo_conf_slider.setRange(10, 95)
        self.yolo_conf_slider.setValue(int(CONFIG["yolo_conf"] * 100))
        self.yolo_conf_label = QLabel(f"{CONFIG['yolo_conf']:.2f}")
        conf_row.addWidget(self.yolo_conf_slider)
        conf_row.addWidget(self.yolo_conf_label)
        g1l.addLayout(conf_row)

        self.btn_edit_roi = QPushButton("✏️ Thiết lập vùng bảo vệ")
        g1l.addWidget(self.btn_edit_roi)
        
        self.status_cam1 = QLabel("● Đang ngắt kết nối")
        self.status_cam1.setStyleSheet("color: #f85149;")
        g1l.addWidget(self.status_cam1)
        
        self.stats_cam1 = QLabel("Người: 0 | Xâm nhập: 0")
        g1l.addWidget(self.stats_cam1)
        left_layout.addWidget(g1)

        # Cấu hình Camera 2
        g2 = QGroupBox("🎭 Camera 2 – Nhận diện khuôn mặt")
        g2l = QVBoxLayout(g2)

        # Widget thêm người
        g_enroll = QGroupBox("➕ Thêm khuôn mặt")
        g_enroll_layout = QVBoxLayout(g_enroll)

        self.enroll_widget = EnrollWidget(self)
        g_enroll_layout.addWidget(self.enroll_widget)

        left_layout.addWidget(g_enroll)
        
        g2l.addWidget(QLabel("Ngưỡng nhận diện chính xác:"))
        thresh_row = QHBoxLayout()
        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(30, 95)
        self.thresh_slider.setValue(int(CONFIG["face_threshold"] * 100))
        self.thresh_label = QLabel(f"{CONFIG['face_threshold']:.2f}")
        thresh_row.addWidget(self.thresh_slider)
        thresh_row.addWidget(self.thresh_label)
        g2l.addLayout(thresh_row)

        self.btn_refresh_db = QPushButton("🔄 Cập nhật CS dữ liệu mặt")
        g2l.addWidget(self.btn_refresh_db)
        
        self.status_cam2 = QLabel("● Đang ngắt kết nối")
        self.status_cam2.setStyleSheet("color: #f85149;")
        g2l.addWidget(self.status_cam2)
        
        self.stats_cam2 = QLabel("Khuôn mặt: 0 | Đã nhận diện: 0")
        g2l.addWidget(self.stats_cam2)
        left_layout.addWidget(g2)

        # MongoDB
        # gdb = QGroupBox("🗄️ Cơ sở dữ liệu MongoDB")
        # gdbl = QVBoxLayout(gdb)
        # gdbl.addWidget(QLabel("Địa chỉ URI:"))
        # self.mongo_uri_input = QLineEdit(CONFIG["mongo_uri"])
        # gdbl.addWidget(self.mongo_uri_input)
        # left_layout.addWidget(gdb)

        # Nút điều khiển chính
        btn_row = QHBoxLayout()
        self.btn_connect = QPushButton("▶ KẾT NỐI")
        self.btn_connect.setObjectName("btn_connect")
        self.btn_disconnect = QPushButton("■ DỪNG")
        self.btn_disconnect.setObjectName("btn_disconnect")
        self.btn_disconnect.setEnabled(False)
        btn_row.addWidget(self.btn_connect)
        btn_row.addWidget(self.btn_disconnect)
        left_layout.addLayout(btn_row)

        # Nhật ký
        glog = QGroupBox("📋 Nhật ký sự kiện")
        glogl = QVBoxLayout(glog)
        self.event_log = QTextEdit()
        self.event_log.setReadOnly(True)
        glogl.addWidget(self.event_log)
        btn_clear_log = QPushButton("Xóa nhật ký")
        btn_clear_log.clicked.connect(self.event_log.clear)
        glogl.addWidget(btn_clear_log)
        left_layout.addWidget(glog)

        root.addWidget(left_panel)

        # ── VÙNG HIỂN THỊ VIDEO BÊN PHẢI ──────────────────────────────────────
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(4) # Giảm khoảng cách giữa tiêu đề và video

        # Thu nhỏ dải tiêu đề Camera
        cam_labels_row = QHBoxLayout()
        lbl1 = QLabel("📹 CAM 1 - PHÁT HIỆN XÂM NHẬP")
        lbl2 = QLabel("🎭 CAM 2 - NHẬN DIỆN KHUÔN MẶT")
        for lbl in [lbl1, lbl2]:
            lbl.setFixedHeight(22) # Ép chiều cao cực nhỏ
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("""
                color: #58a6ff; 
                font-weight: bold; 
                font-size: 11px; 
                background: #161b22; 
                border-radius: 3px;
            """)
        cam_labels_row.addWidget(lbl1)
        cam_labels_row.addWidget(lbl2)
        right_layout.addLayout(cam_labels_row)

        video_splitter = QSplitter(Qt.Horizontal)
        self.video_widget_1 = VideoWidget(enable_roi_edit=True)
        self.video_widget_2 = VideoWidget(enable_roi_edit=False)
        video_splitter.addWidget(self.video_widget_1)
        video_splitter.addWidget(self.video_widget_2)
        video_splitter.setSizes([700, 700])
        right_layout.addWidget(video_splitter)

        root.addWidget(right_panel, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Sẵn sàng. Vui lòng cấu hình URL và nhấn KẾT NỐI.")

    def _connect_signals(self):
        self.btn_connect.clicked.connect(self._start_all)
        self.btn_disconnect.clicked.connect(self._stop_all)
        self.btn_edit_roi.clicked.connect(self._open_roi_dialog)
        self.btn_refresh_db.clicked.connect(self._refresh_db)
        
        self.yolo_conf_slider.valueChanged.connect(self._update_yolo_conf)
        self.thresh_slider.valueChanged.connect(self._update_threshold)
        self.video_widget_1.roi_updated.connect(self._apply_roi)

    def _update_yolo_conf(self, v):
        val = v / 100
        self.yolo_conf_label.setText(f"{val:.2f}")
        CONFIG["yolo_conf"] = val
        print(f"[GUI] YOLO conf -> {val}")
        if self.detector1:
            self.detector1.set_conf(val)

    def _update_threshold(self, v):
        val = v / 100
        self.thresh_label.setText(f"{val:.2f}")
        CONFIG["face_threshold"] = val
        if self.recognizer2:
            self.recognizer2.set_threshold(val)
        print(f"[GUI] Face threshold -> {val:.2f}")

    def _start_all(self):
        # CONFIG["cam1_url"] = self.cam1_url.text().strip()
        # CONFIG["cam2_url"] = self.cam2_url.text().strip()
        # CONFIG["mongo_uri"] = self.mongo_uri_input.text().strip()

        self._log_event("🚀 Đang khởi tạo các luồng camera...")

        # Camera 1 Setup
        self.grabber1 = FrameGrabberThread(CONFIG["cam1_url"], cam_id=1)
        self.detector1 = IntrusionDetectionThread(self.grabber1)
        self.grabber1.connection_status.connect(self._on_cam1_status)
        self.detector1.frame_ready.connect(self.video_widget_1.update_frame)
        self.detector1.intrusion_alert.connect(self._log_alert)
        self.detector1.stats_update.connect(
            lambda p, i: self.stats_cam1.setText(f"Người: {p} | Xâm nhập: {i}")
        )
        self.grabber1.start()
        self.detector1.start()

        # Camera 2 Setup
        self.grabber2 = FrameGrabberThread(CONFIG["cam2_url"], cam_id=2)
        self.recognizer2 = FaceRecognitionThread(self.grabber2)
        self.grabber2.connection_status.connect(self._on_cam2_status)
        self.recognizer2.frame_ready.connect(self.video_widget_2.update_frame)
        self.recognizer2.recognition_event.connect(lambda n: self._log_event(f"👤 Nhận diện: {n}"))
        self.recognizer2.stats_update.connect(
            lambda f, r: self.stats_cam2.setText(f"Khuôn mặt: {f} | Đã nhận diện: {r}")
        )
        self.grabber2.start()
        self.recognizer2.start()

        self.btn_connect.setEnabled(False)
        self.btn_disconnect.setEnabled(True)

    def _stop_all(self):
        self._log_event("⏹ Đang dừng tất cả các luồng...")

        threads = [self.detector1, self.recognizer2, self.grabber1, self.grabber2]

        # stop
        for t in threads:
            if t:
                t.stop()

        # wait NGẮN (không block lâu)
        for t in threads:
            if t:
                t.wait(500)   # 🔥 chỉ 0.5s

        self.grabber1 = self.grabber2 = None
        self.detector1 = self.recognizer2 = None

    def _open_roi_dialog(self):
        current = self.detector1.roi_points if self.detector1 else DEFAULT_ROI
        dlg = ROIDialog(current, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            roi = dlg.get_roi()
            if roi: self._apply_roi(roi)

    def _apply_roi(self, points):
        if self.detector1:
            self.detector1.set_roi(points)
            self._log_event(f"✏️ Cập nhật vùng bảo vệ: {len(points)} điểm")

    def _refresh_db(self):
        if self.recognizer2:
            self.recognizer2.refresh_database()
            self._log_event("🔄 Đã cập nhật lại cơ sở dữ liệu khuôn mặt")

    def _on_cam1_status(self, connected, msg):
        self.status_cam1.setText("● Đã kết nối" if connected else f"● Lỗi: {msg}")
        self.status_cam1.setStyleSheet("color: #3fb950;" if connected else "color: #f85149;")

    def _on_cam2_status(self, connected, msg):
        self.status_cam2.setText("● Đã kết nối" if connected else f"● Lỗi: {msg}")
        self.status_cam2.setStyleSheet("color: #3fb950;" if connected else "color: #f85149;")

    def _log_event(self, msg):
        self.event_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def _log_alert(self, msg):
        time_str = datetime.now().strftime('%H:%M:%S')
        self.event_log.append(f'<span style="color:#f85149;font-weight:bold;">[{time_str}] ⚠️ {msg}</span>')

    def closeEvent(self, event):
        self._stop_all()
        event.accept()

if __name__ == "__main__":
    from datetime import datetime
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())