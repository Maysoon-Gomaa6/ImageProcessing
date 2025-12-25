import sys
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QSlider, QStackedWidget
)
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt


# ================= Filters =================

def log_filter(img):
    img = img.astype(np.float32)
    c = 255 / np.log(1 + np.max(img))
    return np.uint8(c * np.log(1 + img))

def gamma_filter(img, gamma):
    img = img / 255.0
    return np.uint8(np.power(img, gamma) * 255)

def negative_filter(img):
    return 255 - img

def average_filter(img):
    return cv2.blur(img, (5, 5))

def min_filter(img):
    return cv2.erode(img, np.ones((3, 3), np.uint8))

def max_filter(img):
    return cv2.dilate(img, np.ones((3, 3), np.uint8))

def median_filter(img):
    return cv2.medianBlur(img, 5)

def histogram_equalization(img):
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# ================= Main App =================

class ImageFilterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Filters Studio")
        self.resize(1300, 720)

        # -------- background --------
        self.bg = QLabel(self)
        self.bg.setPixmap(QPixmap(r"D:\FinalProject\ImageProcessing\ImageProcessing\background.jpg"))
        self.bg.setScaledContents(True)
        self.bg.lower()

        # -------- overlay --------
        self.overlay = QWidget(self)
        self.overlay.setStyleSheet("background-color: rgba(0,0,0,80);")
        self.overlay.hide()

        self.is_dark = False
        self.original = None
        self.image = None
        self.history = []
        self.all_buttons = []

        self.stack = QStackedWidget(self)
        self.setCentralWidget(self.stack)

        self.home_page()
        self.low_pass_page()
        self.high_pass_page()
        self.histogram_page()

        # -------- theme button --------
        self.theme_btn = QPushButton("🌙", self)
        self.theme_btn.setFixedSize(42, 42)
        self.theme_btn.move(15, 5)
        self.theme_btn.clicked.connect(self.toggle_theme)
        self.theme_btn.setStyleSheet("""
            QPushButton{
                background: transparent;
                border: none;
                font-size: 26px;
            }
            QPushButton:hover{font-size:28px;}
        """)
        self.theme_btn.raise_()

        self.apply_light_theme()

    def resizeEvent(self, event):
        self.bg.setGeometry(0, 0, self.width(), self.height())
        self.overlay.setGeometry(0, 0, self.width(), self.height())
        super().resizeEvent(event)

    # ================= Styles =================

    def button_light(self):
        return """
        QPushButton{
            background:qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 #B983FF, stop:1 #8E44AD);
            color:white;
            font-size:16px;
            padding:14px;
            border-radius:16px;
        }
        QPushButton:hover{
            background:qlineargradient(x1:1,y1:0,x2:0,y2:1,
                stop:0 #CDB4FF, stop:1 #9D4EDD);
        }
        QPushButton:pressed{
            background:qlineargradient(x1:0,y1:1,x2:1,y2:0,
                stop:0 #7B2CBF, stop:1 #5A189A);
        }
        """

    def button_dark(self):
        return """
        QPushButton{
            background:qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 #5A189A, stop:1 #3C096C);
            color:white;
            font-size:16px;
            padding:14px;
            border-radius:16px;
        }
        QPushButton:hover{
            background:qlineargradient(x1:1,y1:0,x2:0,y2:1,
                stop:0 #7B2CBF, stop:1 #5A189A);
        }
        QPushButton:pressed{
            background:qlineargradient(x1:0,y1:1,x2:1,y2:0,
                stop:0 #3C096C, stop:1 #240046);
        }
        """

    # ================= Theme =================

    def toggle_theme(self):
        self.is_dark = not self.is_dark
        if self.is_dark:
            self.overlay.show()
            self.theme_btn.setText("☀️")
            for b in self.all_buttons:
                b.setStyleSheet(self.button_dark())
        else:
            self.overlay.hide()
            self.theme_btn.setText("🌙")
            for b in self.all_buttons:
                b.setStyleSheet(self.button_light())

    def apply_light_theme(self):
        for b in self.all_buttons:
            b.setStyleSheet(self.button_light())

    # ================= Pages =================

    def home_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        title = QLabel("Image Filters Studio")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:38px;color:#E0AAFF;")

        btn_low = QPushButton("Low Pass")
        btn_high = QPushButton("Intensity")
        btn_hist = QPushButton("Histogram")

        for btn in (btn_low, btn_high, btn_hist):
            btn.setFixedSize(280, 60)
            self.all_buttons.append(btn)

        btn_low.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        btn_high.clicked.connect(lambda: self.stack.setCurrentIndex(2))
        btn_hist.clicked.connect(lambda: self.stack.setCurrentIndex(3))

        layout.addStretch()
        layout.addWidget(title)
        layout.addSpacing(30)
        layout.addWidget(btn_low, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(btn_high, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(btn_hist, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()

        self.stack.addWidget(page)

    # ================= Filter Pages =================

    def low_pass_page(self):
        self.stack.addWidget(self.filter_page(
            "Low Pass Filters",
            [
                ("Upload Image", None),
                ("Average", average_filter),
                ("Median", median_filter),
                ("Min", min_filter),
                ("Max", max_filter),
            ]
        ))

    def high_pass_page(self):
        self.stack.addWidget(self.filter_page(
            "High / Intensity Filters",
            [
                ("Upload Image", None),
                ("Log", log_filter),
                ("Negative", negative_filter),
            ],
            gamma=True
        ))

    def histogram_page(self):
        self.stack.addWidget(self.filter_page(
            "Histogram Filters",
            [
                ("Upload Image", None),
                ("Histogram Equalization", histogram_equalization),
            ]
        ))

    def filter_page(self, title_text, filters, gamma=False):
        page = QWidget()
        main = QHBoxLayout(page)

        left = QVBoxLayout()
        images = QHBoxLayout()

        title = QLabel(title_text)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:22px;color:#E0AAFF;")
        left.addWidget(title)

        for name, func in filters:
            btn = QPushButton(name)
            self.all_buttons.append(btn)
            if func is None:
                btn.clicked.connect(lambda _, p=page: self.load_image(p))
            else:
                btn.clicked.connect(lambda _, f=func, p=page: self.apply_filter(f, p))
            left.addWidget(btn)

        # Undo
        undo_btn = QPushButton("Undo")
        self.all_buttons.append(undo_btn)
        undo_btn.clicked.connect(lambda _, p=page: self.undo_image(p))
        left.addWidget(undo_btn)

        # Restart
        reset_btn = QPushButton("Restart Image")
        self.all_buttons.append(reset_btn)
        reset_btn.clicked.connect(lambda _, p=page: self.reset_image(p))
        left.addWidget(reset_btn)

        # Save
        save_btn = QPushButton("Save Image")
        self.all_buttons.append(save_btn)
        save_btn.clicked.connect(lambda _, p=page: self.save_image(p))
        left.addWidget(save_btn)

        # ===== Gamma (Label + Slider + Value) =====
        if gamma:
            gamma_row = QHBoxLayout()

            gamma_label = QLabel("Gamma:")
            gamma_label.setStyleSheet("font-size:14px;color:#E0AAFF;")

            gamma_value = QLabel("1.00")
            gamma_value.setStyleSheet("font-size:14px;color:#E0AAFF;")

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(10)
            slider.setMaximum(300)
            slider.setValue(100)

            def update_gamma(v, p=page):
                g = v / 100
                gamma_value.setText(f"{g:.2f}")
                self.apply_gamma(v, p)

            slider.valueChanged.connect(update_gamma)

            gamma_row.addWidget(gamma_label)
            gamma_row.addWidget(slider)
            gamma_row.addWidget(gamma_value)
            left.addLayout(gamma_row)

        back = QPushButton("⬅ Back")
        self.all_buttons.append(back)
        back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        left.addWidget(back)
        left.addStretch()

        def image_block(text):
            box = QVBoxLayout()
            t = QLabel(text)
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setStyleSheet("font-size:16px;color:#E0AAFF;")
            lbl = QLabel()
            lbl.setFixedSize(450, 350)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setScaledContents(True)
            lbl.setStyleSheet("border:2px dashed #9C27B0;")
            box.addWidget(t)
            box.addWidget(lbl)
            return box, lbl

        o_box, page.original_label = image_block("Original Image")
        p_box, page.processed_label = image_block("Processed Image")

        images.addLayout(o_box)
        images.addLayout(p_box)

        main.addLayout(left, 2)
        main.addLayout(images, 6)

        return page

    # ================= Logic =================

    def load_image(self, page):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            return
        self.original = img
        self.image = img.copy()
        self.history.clear()
        self.show_image(self.original, page.original_label)
        self.show_image(self.image, page.processed_label)

    def undo_image(self, page):
        if not self.history:
            return
        self.image = self.history.pop()
        self.show_image(self.original, page.original_label)
        self.show_image(self.image, page.processed_label)

    def reset_image(self, page):
        if self.original is None:
            return
        self.history.clear()
        self.image = self.original.copy()
        self.show_image(self.original, page.original_label)
        self.show_image(self.image, page.processed_label)

    def save_image(self, page):
        if self.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            "PNG Image (*.png);;JPEG Image (*.jpg);;Bitmap Image (*.bmp)"
        )
        if path:
            cv2.imwrite(path, self.image)

    def show_image(self, img, label):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qimg))

    def apply_filter(self, func, page):
        if self.image is None:
            return
        self.history.append(self.image.copy())
        self.image = func(self.image)
        self.show_image(self.original, page.original_label)
        self.show_image(self.image, page.processed_label)

    def apply_gamma(self, value, page):
        if self.original is None:
            return
        self.history.append(self.image.copy())
        self.image = gamma_filter(self.original, value / 100)
        self.show_image(self.original, page.original_label)
        self.show_image(self.image, page.processed_label)


# ================= Run =================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ImageFilterApp()
    window.show()
    sys.exit(app.exec())

