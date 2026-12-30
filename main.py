import sys
import os
import time
import cv2
import torch
import pygame
import torch

from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
)
from PyQt5.QtWidgets import QSizePolicy
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QTimer

if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign.pt")


def image_path(folder, label):
    base = os.path.join(ASSETS_DIR, folder, label)
    png = f"{base}.png"
    return png if os.path.exists(png) else f"{base}.jpg"


class YOLOv5GUI(QWidget):

    def __init__(self):
        super().__init__()

        # ==================================================
        # HEADER
        # ==================================================
        header = QFrame()
        header.setFixedHeight(80)

        header.setStyleSheet("""
            QFrame{
                background:#2E7D32;
                border:none;
            }
        """)

        title = QLabel("ISYARAT MENGAJI AI")

        title.setFont(QFont("Arial", 22, QFont.Bold))

        title.setStyleSheet("""
            color:white;
            padding-left:15px;
        """)

        status_ai = QLabel("🟢 AI AKTIF")

        status_ai.setFont(QFont("Arial", 14, QFont.Bold))

        status_ai.setStyleSheet("""
            color:white;
            padding-right:15px;
        """)

        header_layout = QHBoxLayout()
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(status_ai)
        header.setLayout(header_layout)

        # ===============================
        # LOAD YOLOv5 MODEL online
        # ===============================

        self.model = torch.hub.load(
            "ultralytics/yolov5", "custom",
            path=MODEL_PATH,
            force_reload=False
        )
        self.model.conf = 0.5

        # ===============================
        # INIT SOUND
        # ===============================
        pygame.mixer.init()

        self.last_detected = ""
        self.last_sound_time = 0
        self.cooldown = 2  # detik

        # ===============================
        # CAMERA
        # ===============================
        self.cap = None
        self.timer = QTimer()

        # ===============================
        # WINDOW
        # ===============================
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.showFullScreen()

        # ===============================
        # VIDEO
        # ===============================
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("KAMERA YOLOv5")
        self.video_label.setStyleSheet("background-color:black;")
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setMinimumSize(0, 0)

        # ==================================================
        # HURUF DETEKSI
        # ==================================================
        huruf_frame = QFrame()

        huruf_frame.setStyleSheet("""
            QFrame{
                background:white;
                border-radius:15px;
                border:1px solid #dcdcdc;
            }
        """)

        huruf_title = QLabel("Huruf Terdeteksi")
        huruf_title.setAlignment(Qt.AlignCenter)
        huruf_title.setFont(QFont("Arial", 16, QFont.Bold))
        self.label_huruf = QLabel()
        self.label_huruf.setAlignment(Qt.AlignCenter)
        self.label_huruf.setFixedHeight(250)

        self.label_huruf.setStyleSheet("""
            border:2px dashed #cccccc;
            background:white;
        """)

        self.nama_huruf = QLabel("-")
        self.nama_huruf.setAlignment(Qt.AlignCenter)
        self.nama_huruf.setFont(QFont("Arial", 24, QFont.Bold))
        self.nama_huruf.setStyleSheet("""
            color:#2E7D32;
        """)

        self.confidence_label = QLabel("Confidence : 0.00%")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        self.confidence_label.setFont(QFont("Arial", 14, QFont.Bold))
        self.confidence_label.setStyleSheet("""
            QLabel{
                color: red;
                background: white;
                border: 1px solid #dcdcdc;
                border-radius: 8px;
                padding: 5px;
            }
        """)

        huruf_layout = QVBoxLayout()
        huruf_layout.addWidget(huruf_title)
        huruf_layout.addWidget(self.label_huruf)
        huruf_layout.addWidget(self.nama_huruf)
        huruf_layout.addWidget(self.confidence_label)
        huruf_frame.setLayout(huruf_layout)

        # ==================================================
        # GERAKAN REFERENSI
        # ==================================================
        gerakan_frame = QFrame()

        gerakan_frame.setStyleSheet("""
            QFrame{
                background:white;
                border-radius:15px;
                border:1px solid #dcdcdc;
            }
        """)

        gerakan_title = QLabel("Gerakan Referensi")
        gerakan_title.setAlignment(Qt.AlignCenter)
        gerakan_title.setFont(QFont("Arial", 16, QFont.Bold))
        self.label_gerakan = QLabel()
        self.label_gerakan.setAlignment(Qt.AlignCenter)
        self.label_gerakan.setFixedHeight(250)

        self.label_gerakan.setStyleSheet("""
            border:2px dashed #cccccc;
            background:white;
        """)

        gerakan_layout = QVBoxLayout()
        gerakan_layout.addWidget(gerakan_title)
        gerakan_layout.addWidget(self.label_gerakan)
        gerakan_frame.setLayout(gerakan_layout)

        # ==================================================
        # PANEL KANAN
        # ==================================================
        right_panel = QVBoxLayout()
        right_panel.addWidget(huruf_frame, 1)
        right_panel.addWidget(gerakan_frame, 1)

        # ==================================================
        # CONTENT
        # ==================================================
        content_layout = QHBoxLayout()
        content_layout.addWidget(self.video_label, 3)
        content_layout.addLayout(right_panel, 2)

        # ==================================================
        # BUTTON
        # ==================================================
        self.btn_start = QPushButton("▶ MULAI")
        self.btn_stop = QPushButton("⏸ STOP")
        self.btn_reset = QPushButton("🔄 RESET")
        self.btn_exit = QPushButton("❌ KELUAR")

        for btn in [self.btn_start, self.btn_stop, self.btn_reset, self.btn_exit]:
            btn.setMinimumHeight(60)
            btn.setFont(QFont("Arial", 12, QFont.Bold))

        self.btn_start.setStyleSheet("""
            QPushButton{
                background:#2ecc71;
                color:white;
                border:none;
                border-radius:10px;
            }
            QPushButton:hover{
                background:#27ae60;
            }
        """)

        self.btn_stop.setStyleSheet("""
            QPushButton{
                background:#e74c3c;
                color:white;
                border:none;
                border-radius:10px;
            }
            QPushButton:hover{
                background:#c0392b
            }
        """)

        self.btn_reset.setStyleSheet("""
            QPushButton{
                background:#f39c12;
                color:white;
                border:none;
                border-radius:10px;
            }
            QPushButton:hover{
                background:#e67e22;
            }
        """)

        self.btn_exit.setStyleSheet("""
            QPushButton{
                background:#34495e;
                color:white;
                border:none;
                border-radius:10px;
            }
            QPushButton:hover{
                background:#2c3e50;
            }
        """)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_reset.clicked.connect(self.reset_detection)
        self.btn_exit.clicked.connect(self.exit_app)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_start)
        button_layout.addWidget(self.btn_stop)
        button_layout.addWidget(self.btn_reset)
        button_layout.addWidget(self.btn_exit)

        # ==================================================
        # MAIN LAYOUT
        # ==================================================

        main_layout = QVBoxLayout()
        main_layout.addWidget(header)
        main_layout.addLayout(content_layout)
        main_layout.addLayout(button_layout)

        content_layout.addWidget(self.video_label)

        self.setLayout(main_layout)

        self.timer.timeout.connect(self.update_frame)

    # ==========================================
    # SHOW HURUF
    # ==========================================

    def show_huruf(self, label):

        filename = image_path("huruf", label)

        if os.path.exists(filename):

            pixmap = QPixmap(filename)

            self.label_huruf.setPixmap(
                pixmap.scaled(
                    self.label_huruf.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

        else:
            print(f"File gambar tidak ditemukan : {filename}")

    # ==========================================
    # SHOW ISYARAT
    # ==========================================

    def show_gerakan(self, label):

        filename = image_path("gerakan", label)

        if os.path.exists(filename):

            pixmap = QPixmap(filename)

            self.label_gerakan.setPixmap(
                pixmap.scaled(
                    self.label_gerakan.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

        else:
            print(f"File gambar tidak ditemukan : {filename}")

    # ==========================================
    # PLAY SOUND
    # ==========================================
    def play_sound(self, label):

        filename = os.path.join(ASSETS_DIR, "suara", f"{label}.mp3")

        if os.path.exists(filename):

            # hentikan suara sebelumnya
            pygame.mixer.music.stop()

            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

        else:
            print(f"File suara tidak ditemukan : {filename}")

    # ==========================================
    # START
    # ==========================================
    def start_detection(self):

        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.timer.start(80)

    # ==========================================
    # STOP
    # ==========================================
    def stop_detection(self):

        self.timer.stop()

        if self.cap:
            self.cap.release()
            self.cap = None

        pygame.mixer.music.stop()

        self.video_label.clear()

    # ==========================================
    # RESET
    # ==========================================
    def reset_detection(self):

        self.timer.stop()

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        pygame.mixer.music.stop()

        self.video_label.clear()
        self.video_label.setText("KAMERA YOLOv5")

        time.sleep(2)

        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.timer.start(80)

    # ==========================================
    # EXIT
    # ==========================================
    def exit_app(self):

        self.stop_detection()
        self.close()

    # ==========================================
    # UPDATE FRAME
    # ==========================================
    def update_frame(self):

        if self.cap is None:
            return

        ret, frame = self.cap.read()

        if not ret:
            return

        results = self.model(frame)
        pred = results.xyxy[0]
        if len(pred):
            # confidence tertinggi
            best = pred[pred[:, 4].argmax()]
            confidence = float(best[4])
            cls = int(best[5])
            label = self.model.names[cls]
            now = time.time()
            if confidence >= self.model.conf:

                if (
                    label != self.last_detected
                    or now - self.last_sound_time > self.cooldown
                ):
                    self.last_detected = label
                    self.last_sound_time = now

                    print(f"Terdeteksi : {label}")

                    # Putar suara
                    self.play_sound(label)

                    # Tampilkan gambar huruf
                    self.show_huruf(label)

                    # Tampilkan gambar gerakan
                    self.show_gerakan(label)
        # ===============================
        # CONVEDEN
        # ===============================

        results = self.model(frame)
        pred = results.xyxy[0]

        if len(pred):
            # Deteksi dengan confidence tertinggi
            best = pred[pred[:, 4].argmax()]
            confidence = float(best[4])  # Nilai 0.0 - 1.0
            cls = int(best[5])
            label = self.model.names[cls]

            # Tampilkan confidence dalam persen
            confidence_percent = confidence * 100
            self.confidence_label.setText(f"Confidence : {confidence_percent:.2f}%")

            now = time.time()

            if confidence >= 0.8:
                color = "green"
            elif confidence >= 0.5:
                color = "orange"
            else:
                color = "red"

            self.confidence_label.setStyleSheet(f"""
            QLabel {{
                color: {color};
                font-weight: bold;
            }}
            """)

            if confidence >= self.model.conf:

                if (
                    label != self.last_detected
                    or now - self.last_sound_time > self.cooldown
                ):
                    self.last_detected = label
                    self.last_sound_time = now
                    print("Terdeteksi :", label)
                    self.play_sound(label)
        else:
            # Jika tidak ada objek terdeteksi
            self.confidence_label.setText("Confidence : 0%")

        # ===============================
        # DRAW RESULT
        # ===============================
        frame = results.render()[0]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        self.video_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.video_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation
            )
        )

    # ==========================================
    # ESC EXIT
    # ==========================================
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.exit_app()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YOLOv5GUI()
    window.show()
    sys.exit(app.exec_())
