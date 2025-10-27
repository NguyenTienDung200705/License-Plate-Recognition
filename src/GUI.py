import os
import sys
import cv2
import torch
import webbrowser
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QInputDialog, QFileDialog, QMessageBox, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import QTimer, Qt, QUrl
from PyQt5.QtWebEngineWidgets import QWebEngineView
from main import (load_config, load_crnn_model, get_yolo_model,recognize_from_image, recognize_from_frame)

class LicensePlateGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE")
        self.setGeometry(200, 100, 900, 700)
        self.setStyleSheet("background-color: #f8f9fa;")

        self.cfg = load_config("src/config.yaml")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_model = get_yolo_model(self.cfg["paths"]["yolo_weights"])
        self.crnn_model, self.charset = load_crnn_model(self.cfg["paths"]["crnn_weights"], self.device)

        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.title_label = QLabel("HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE")
        self.title_label.setFont(QFont("Arial", 20, QFont.Bold))
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("background-color: #0d6efd; color: white; padding: 10px;")

        self.btn_select = QPushButton("Chọn Ảnh/Video")
        # self.btn_link = QPushButton("Mở Liên Kết")
        self.btn_camera = QPushButton("Mở Camera")
        self.btn_stop = QPushButton("Dừng Camera")
        self.btn_exit = QPushButton("Thoát")

        self.web_view = QWebEngineView()
        self.web_view.hide()

        for btn in [self.btn_select, self.btn_camera, self.btn_stop, self.btn_exit]:
            btn.setFont(QFont("Arial", 12))
            btn.setFixedWidth(180)
            btn.setStyleSheet("""QPushButton {background-color: #198754; color: white; border-radius: 8px; padding: 8px;}QPushButton:hover {background-color: #157347;}""")

        self.btn_camera.setStyleSheet("background-color: #0d6efd; color: white; border-radius: 8px; padding: 8px;")
        self.btn_stop.setStyleSheet("background-color: #ffc107; color: black; border-radius: 8px; padding: 8px;")
        self.btn_exit.setStyleSheet("background-color: #dc3545; color: white; border-radius: 8px; padding: 8px;")
        # self.btn_link.setStyleSheet("background-color: #6610f2; color: white; border-radius: 8px; padding: 8px;")

        self.btn_select.clicked.connect(self.load_image)
        # self.btn_link.clicked.connect(self.open_link)
        self.btn_camera.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_camera)
        self.btn_exit.clicked.connect(self.close)

        self.image_label = QLabel("KHUNG HIỂN THỊ ẢNH / VIDEO")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""background-color: #dee2e6; border: 2px solid #6c757d;""")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setMinimumHeight(400)

        self.result_label = QLabel("Kết quả OCR: ")
        self.result_label.setFont(QFont("Arial", 16))
        self.result_label.setAlignment(Qt.AlignCenter)

        main_layout = QVBoxLayout()
        btn_layout = QHBoxLayout()

        btn_layout.addWidget(self.btn_select)
        btn_layout.addWidget(self.btn_camera)
        # btn_layout.addWidget(self.btn_link)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_exit)

        main_layout.addWidget(self.title_label)
        main_layout.addLayout(btn_layout)
        main_layout.addWidget(self.image_label)
        # main_layout.addWidget(self.web_view) 
        main_layout.addWidget(self.result_label)
        self.setLayout(main_layout)

    def load_image(self):
        # self.web_view.hide()             # Ẩn khung web nếu đang bật
        # self.image_label.show()
        path, _ = QFileDialog.getOpenFileName(
            self,"Chọn ảnh hoặc video", "", "Media Files (*.jpg *.png *.jpeg *.mp4 *.avi *.mov *.mkv)")

        if not path:
            return
        ext = os.path.splitext(path)[-1].lower()

        if ext in [".jpg", ".jpeg", ".png"]:
            results = recognize_from_image(
                path, self.yolo_model, self.crnn_model, self.cfg, self.charset, self.device
            )
            if not results:
                QMessageBox.warning(self, "Không tìm thấy biển số", "Không phát hiện được biển số nào trong ảnh.")
                return

            img_result, text = results[0]
            self.display_image(img_result)
            self.result_label.setText(f"Kết quả OCR: {text}")

        elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                QMessageBox.critical(self, "Lỗi", "Không mở được video!")
                return
            self.timer.start(30)  

        else:
            QMessageBox.warning(self, "Định dạng không hợp lệ", "Vui lòng chọn ảnh hoặc video hợp lệ!")
    """
    def open_link(self):
        url, ok = QInputDialog.getText(
            self, "Mở Liên Kết", "Nhập URL cần mở:", text="https://www.youtube.com/"
        )
        if ok and url:
            if not url.startswith("http"):
                url = "https://" + url
            self.image_label.hide()      # Ẩn khung ảnh
            self.web_view.show()         # Hiện khung web
            self.web_view.setFixedHeight(400)
            self.web_view.load(QUrl(url))
    """
    def start_camera(self):
        # self.web_view.hide()
        # self.image_label.show()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Lỗi", "Không mở được camera!")
            return
        self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        frame_result, text = recognize_from_frame(frame, self.yolo_model, self.crnn_model, self.cfg, self.charset, self.device)
        self.display_image(frame_result)
        self.result_label.setText(f"Kết quả OCR: {text}")

    def stop_camera(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()

    def display_image(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        scaled = qt_img.scaled(800, 400, Qt.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(scaled))

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LicensePlateGUI()
    win.show()
    sys.exit(app.exec_())
