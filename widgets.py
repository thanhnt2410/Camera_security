import cv2
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import (
    QLabel, QDialog, QVBoxLayout, QTextEdit, QDialogButtonBox, QSizePolicy
)
from typing import Optional, List, Tuple

class VideoWidget(QLabel):
    """
    Widget hiển thị video từ Camera.
    Hỗ trợ vẽ vùng phát hiện (ROI) bằng chuột.
    """
    roi_updated = pyqtSignal(list) # Gửi danh sách tọa độ ROI đã chuẩn hóa

    def __init__(self, enable_roi_edit: bool = False, parent=None):
        super().__init__(parent)
        self.enable_roi_edit = enable_roi_edit
        self._roi_edit_mode = False
        self._click_points = []
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #0a0a0f; border: 1px solid #1e3a5f;")

        # Hiển thị trạng thái chờ ban đầu
        self._show_placeholder()

    def _show_placeholder(self):
        """Hiển thị thông báo khi chưa có luồng video."""
        pixmap = QPixmap(640, 360)
        pixmap.fill(QColor("#0a0a0f"))
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor("#1e3a5f"), 1))
        painter.setFont(QFont("Segoe UI", 12))
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "⬛  MẤT TÍN HIỆU")
        painter.end()
        self.setPixmap(pixmap)

    def update_frame(self, frame):
        """Cập nhật khung hình mới từ OpenCV và hiển thị lên giao diện."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(pixmap)

    def start_roi_edit(self):
        """Bật chế độ vẽ vùng bảo vệ bằng chuột."""
        self._roi_edit_mode = True
        self._click_points = []
        self.setCursor(Qt.CrossCursor)

    def finish_roi_edit(self):
        """Kết thúc vẽ và gửi tọa độ đã chuẩn hóa về chương trình chính."""
        self._roi_edit_mode = False
        self.setCursor(Qt.ArrowCursor)
        if len(self._click_points) >= 3:
            w, h = self.width(), self.height()
            normalized = [(x / w, y / h) for x, y in self._click_points]
            self.roi_updated.emit(normalized)

    def mousePressEvent(self, event):
        """Xử lý sự kiện click chuột: Trái để chọn điểm, Phải để hoàn tất."""
        if self._roi_edit_mode and event.button() == Qt.LeftButton:
            self._click_points.append((event.x(), event.y()))
        elif self._roi_edit_mode and event.button() == Qt.RightButton:
            self.finish_roi_edit()
        super().mousePressEvent(event)

class ROIDialog(QDialog):
    """Cửa sổ nhập tọa độ vùng phát hiện (ROI) bằng tay."""
    def __init__(self, current_roi: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Chỉnh sửa vùng phát hiện (ROI)")
        self.setMinimumWidth(450)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(
            "Nhập các đỉnh của đa giác theo cặp 'x,y' (tọa độ chuẩn hóa 0.0-1.0).\n"
            "Mỗi đỉnh một dòng. Tối thiểu cần 3 điểm để tạo vùng."
        ))

        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("Ví dụ:\n0.2,0.2\n0.8,0.2\n0.8,0.8\n0.2,0.8")
        
        # Hiển thị tọa độ hiện tại vào khung nhập
        roi_text = "\n".join(f"{x:.3f},{y:.3f}" for x, y in current_roi)
        self.text_edit.setText(roi_text)
        layout.addWidget(self.text_edit)

        # Thay đổi nút bấm sang tiếng Việt
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Xác nhận")
        buttons.button(QDialogButtonBox.Cancel).setText("Hủy bỏ")
        
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_roi(self) -> Optional[List[Tuple]]:
        """Lấy dữ liệu ROI từ khung văn bản sau khi người dùng nhấn Xác nhận."""
        try:
            points = []
            for line in self.text_edit.toPlainText().strip().split("\n"):
                if line.strip():
                    x, y = map(float, line.strip().split(","))
                    # Đảm bảo giá trị nằm trong khoảng 0-1
                    points.append((max(0, min(1, x)), max(0, min(1, y))))
            return points if len(points) >= 3 else None
        except Exception:
            return None