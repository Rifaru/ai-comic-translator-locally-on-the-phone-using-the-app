from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout, QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont


class ResultWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumSize(0, 0)          # ← ФИКС 1: снимает ограничение Windows

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.label = QLabel("")
        self.label.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self.label.setWordWrap(True)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self.label.setStyleSheet("""
            QLabel {
                background-color: rgba(30, 30, 30, 220);
                color: #FFFFFF;
                border: 2px solid #1976D2;
                border-radius: 8px;
                padding: 12px;
            }
        """)

        self.layout.addWidget(self.label)
        self.hide()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.hide()

    def set_text(self, text: str, bbox: dict = None):
        if not text:
            self.hide()
            return

        self.label.setText(text)

        # ← ФИКС 2: явный resize вместо adjustSize()
        # adjustSize() запрашивает размер, который Windows может отвергнуть.
        # Считаем размер сами через sizeHint лейбла.
        hint = self.label.sizeHint()
        self.resize(hint.width(), hint.height())

        if bbox is not None:
            x = bbox.get("left", 0)
            y = bbox.get("top", 0) + bbox.get("height", 0) + 10

            screen_geom = QApplication.primaryScreen().geometry()
            w, h = self.width(), self.height()

            if x + w > screen_geom.width():
                x = screen_geom.width() - w - 10
            if y + h > screen_geom.height():
                y = bbox.get("top", 0) - h - 10

            self.move(max(0, x), max(0, y))

        self.show()