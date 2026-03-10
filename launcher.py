import os
import json

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QLineEdit, QComboBox, QFileDialog, QGroupBox,
    QDoubleSpinBox, QCheckBox, QTabWidget, QWidget, QSizePolicy, QTextEdit
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

SETTINGS_FILE = "ocr_settings.json"

PROMPT_PRESETS = [
    ("SmolVLM — Полное извлечение", "Extract every piece of visible text from this image. Preserve the original line breaks and formatting. Output only the extracted text, nothing else."),
    ("Qwen2-VL — OCR без координат", "Read and extract all the text content from this image. Output only the text, nothing else. Do NOT output coordinates or bounding boxes."),
    ("GOT-OCR-2.0 — Plain text", "OCR"),
    ("Florence-2 — Тег OCR", "<OCR>"),
    ("Универсальный — Безопасный", "Extract all text from this image exactly as it is written."),
]

DEVICE_OPTIONS = [
    ("GPU   (Intel Iris Xe / Встройка)", "GPU"),
    ("CPU   (Процессор)", "CPU"),
    ("AUTO  (OpenVINO выберет лучший GPU)", "AUTO"),
]

QUANT_OPTIONS = [
    ("INT4 — Быстрая, мало памяти (Рекомендуется)", "int4"),
    ("INT8 — Баланс скорости и точности", "int8"),
]

_AUTO_PRESET_MAP = {
    "smolvlm": 0, "smol-vlm": 0,
    "qwen2-vl": 1, "qwen2vl": 1,
    "got-ocr": 2, "got_ocr": 2, "gotocr": 2,
    "florence": 3,
}

_DEFAULTS = {
    "model_path":       "",
    "device":           "GPU",
    "quantization":     "int4",
    "ocr_prompt":       PROMPT_PRESETS[0][1],
    "prompt_index":     0,
    "auto_prompt":      True,
    "upscale_factor":   1.0,     # Стандарт 1.0 для скорости
    "sharpen":          False,
    "enhance_contrast": False,
    "cache_dir":        "model_storage",
    "notes":            "",
}


class LauncherDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️  OCR Translator — Настройки")
        self.setFixedWidth(850)
        self.setMinimumHeight(700)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        self.settings = None
        self._saved = self._load()
        self._build_ui()

    @staticmethod
    def _load() -> dict:
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    return {**_DEFAULTS, **json.load(f)}
            except Exception:
                pass
        return _DEFAULTS.copy()

    @staticmethod
    def _save(data: dict):
        # Сохраняем только известные ключи
        clean = {k: v for k, v in data.items() if k in _DEFAULTS}
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(clean, f, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def closeEvent(self, event):
        self._saved["notes"] = self.inp_notes.toPlainText()
        self._save(self._saved)
        super().closeEvent(event)

    def _scan_local_models(self) -> list[str]:
        cache = self._saved.get("cache_dir", "model_storage")
        found = []
        if not os.path.isdir(cache):
            return found
        for root, dirs, files in os.walk(cache):
            depth = root.replace(cache, "").count(os.sep)
            if depth > 3:
                dirs.clear()
                continue
            if any(f.endswith(".xml") for f in files):
                found.append(root)
        return sorted(found)

    def _refresh_model_list(self):
        current = self.cmb_model.currentData() or self.cmb_model.currentText()
        self.cmb_model.clear()
        for path in self._scan_local_models():
            self.cmb_model.addItem(f"📁  {os.path.basename(path)}", userData=path)

        idx = self.cmb_model.findData(current)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)
        elif current:
            self.cmb_model.insertItem(0, current, userData=current)
            self.cmb_model.setCurrentIndex(0)

        if self.cmb_model.count() == 0:
            self.cmb_model.setPlaceholderText("Моделей нет — скачайте по HF ID ↓")
        self.lbl_model_count.setText(f"Найдено моделей: {self.cmb_model.count()}")

    def _auto_select_prompt(self):
        if not self.chk_auto_prompt.isChecked():
            return
        model_path = (self.cmb_model.currentData() or self.cmb_model.currentText()).lower()
        for keyword, preset_idx in _AUTO_PRESET_MAP.items():
            if keyword in model_path:
                self.cmb_prompt.setCurrentIndex(preset_idx)
                return
        self.cmb_prompt.setCurrentIndex(len(PROMPT_PRESETS) - 1)

    def _build_ui(self):
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tab_main = QWidget()
        tab_adv = QWidget()
        self._build_main_tab(tab_main)
        self._build_advanced_tab(tab_adv)
        tabs.addTab(tab_main, "🚀  Основные")
        tabs.addTab(tab_adv, "🔧  Дополнительно")
        root.addWidget(tabs)

        btn_go = QPushButton("▶  Запустить переводчик")
        btn_go.setMinimumHeight(48)
        btn_go.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        btn_go.setStyleSheet(
            "QPushButton{background:#1976D2;color:#fff;border-radius:6px;border:none}"
            "QPushButton:hover{background:#1565C0}"
        )
        btn_go.clicked.connect(self._on_start)
        root.addWidget(btn_go)

    def _build_main_tab(self, parent: QWidget):
        lay = QVBoxLayout(parent)

        g_model = QGroupBox("🧠  OCR-модель (Выполняется на встроенной графике)")
        g_lay = QVBoxLayout()
        row_model = QHBoxLayout()
        self.cmb_model = QComboBox()
        self.cmb_model.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cmb_model.currentIndexChanged.connect(lambda _: self._auto_select_prompt())
        row_model.addWidget(self.cmb_model, 1)
        btn_refresh = QPushButton("🔄")
        btn_refresh.clicked.connect(self._refresh_model_list)
        row_model.addWidget(btn_refresh)
        btn_browse = QPushButton("📁 Обзор")
        btn_browse.clicked.connect(self._browse_model)
        row_model.addWidget(btn_browse)
        g_lay.addLayout(row_model)

        self.lbl_model_count = QLabel("Найдено моделей: 0")
        g_lay.addWidget(self.lbl_model_count)

        row_hf = QHBoxLayout()
        self.inp_hf = QLineEdit()
        self.inp_hf.setPlaceholderText("HuggingFace ID (напр. HuggingFaceTB/SmolVLM-256M-Instruct)")
        row_hf.addWidget(self.inp_hf, 1)
        self.cmb_quant = QComboBox()
        for label, val in QUANT_OPTIONS:
            self.cmb_quant.addItem(label, userData=val)
        self.cmb_quant.setCurrentIndex(max(0, self.cmb_quant.findData(self._saved.get("quantization", "int4"))))
        row_hf.addWidget(self.cmb_quant)
        btn_hf = QPushButton("⬇ Скачать")
        btn_hf.clicked.connect(self._use_hf_model)
        row_hf.addWidget(btn_hf)
        g_lay.addLayout(row_hf)
        g_model.setLayout(g_lay)
        lay.addWidget(g_model)

        g_dev = QGroupBox("💻  Устройство")
        row_dev = QHBoxLayout()
        self.cmb_dev = QComboBox()
        for label, val in DEVICE_OPTIONS:
            self.cmb_dev.addItem(label, userData=val)
        self.cmb_dev.setCurrentIndex(max(0, self.cmb_dev.findData(self._saved.get("device", "GPU"))))
        row_dev.addWidget(self.cmb_dev, 1)
        lbl_warn = QLabel("⚠️ GOT-OCR будет принудительно запускаться на CPU (баг Intel).")
        lbl_warn.setStyleSheet("color: #d1b200; font-size: 11px;")
        row_dev.addWidget(lbl_warn)
        g_dev.setLayout(row_dev)
        lay.addWidget(g_dev)

        g_prompt = QGroupBox("💬  Промпт")
        p_lay = QVBoxLayout()
        row_preset = QHBoxLayout()
        self.chk_auto_prompt = QCheckBox("Авто")
        self.chk_auto_prompt.setChecked(self._saved.get("auto_prompt", True))
        self.chk_auto_prompt.toggled.connect(lambda c: self._auto_select_prompt() if c else None)
        row_preset.addWidget(self.chk_auto_prompt)

        self.cmb_prompt = QComboBox()
        for name, _ in PROMPT_PRESETS:
            self.cmb_prompt.addItem(name)
        self.cmb_prompt.addItem("✏️  Свой промпт")
        self.cmb_prompt.currentIndexChanged.connect(self._on_prompt_preset)
        row_preset.addWidget(self.cmb_prompt, 1)
        p_lay.addLayout(row_preset)

        self.inp_prompt = QLineEdit()
        idx = self._saved.get("prompt_index", 0)
        if 0 <= idx < len(PROMPT_PRESETS):
            self.cmb_prompt.setCurrentIndex(idx)
            self.inp_prompt.setText(PROMPT_PRESETS[idx][1])
        else:
            self.cmb_prompt.setCurrentIndex(self.cmb_prompt.count() - 1)
            self.inp_prompt.setText(self._saved.get("ocr_prompt", ""))
        p_lay.addWidget(self.inp_prompt)
        g_prompt.setLayout(p_lay)
        lay.addWidget(g_prompt)

        g_notes = QGroupBox("📝  Заметки")
        n_lay = QVBoxLayout()
        self.inp_notes = QTextEdit()
        self.inp_notes.setMaximumHeight(100)
        self.inp_notes.setText(self._saved.get("notes", ""))
        n_lay.addWidget(self.inp_notes)
        g_notes.setLayout(n_lay)
        lay.addWidget(g_notes)

        self._refresh_model_list()
        saved_model = self._saved.get("model_path", "")
        if saved_model:
            cidx = self.cmb_model.findData(saved_model)
            if cidx >= 0:
                self.cmb_model.setCurrentIndex(cidx)
            else:
                self.cmb_model.insertItem(0, saved_model, userData=saved_model)
                self.cmb_model.setCurrentIndex(0)

    def _build_advanced_tab(self, parent: QWidget):
        lay = QVBoxLayout(parent)
        g_pp = QGroupBox("🖼️  Предобработка")
        pp_lay = QVBoxLayout()
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Upscale:"))
        self.spn_up = QDoubleSpinBox()
        self.spn_up.setRange(1.0, 4.0)
        self.spn_up.setSingleStep(0.5)
        self.spn_up.setValue(self._saved.get("upscale_factor", 1.0))
        row1.addWidget(self.spn_up)
        self.chk_sharp = QCheckBox("Резкость")
        self.chk_sharp.setChecked(self._saved.get("sharpen", False))
        row1.addWidget(self.chk_sharp)
        self.chk_contr = QCheckBox("Контраст")
        self.chk_contr.setChecked(self._saved.get("enhance_contrast", False))
        row1.addWidget(self.chk_contr)
        pp_lay.addLayout(row1)
        g_pp.setLayout(pp_lay)
        lay.addWidget(g_pp)
        lay.addStretch()

    def _browse_model(self):
        p = QFileDialog.getExistingDirectory(self, "Выберите папку с моделью")
        if p:
            self.cmb_model.insertItem(0, f"📁  {os.path.basename(p)}", userData=p)
            self.cmb_model.setCurrentIndex(0)

    def _use_hf_model(self):
        hf_id = self.inp_hf.text().strip()
        if hf_id:
            self.cmb_model.insertItem(0, f"🌐  {hf_id}", userData=hf_id)
            self.cmb_model.setCurrentIndex(0)
            self.inp_hf.clear()

    def _on_prompt_preset(self, index: int):
        if index < len(PROMPT_PRESETS):
            self.inp_prompt.setText(PROMPT_PRESETS[index][1])
            self.inp_prompt.setReadOnly(True)
        else:
            self.inp_prompt.setReadOnly(False)

    def _on_start(self):
        model = (self.cmb_model.currentData() or
                 self.cmb_model.currentText().replace("🌐  ", "").replace("📁  ", "").strip())
        if not model:
            return
        self.settings = {
            "model_path":       model,
            "device":           self.cmb_dev.currentData(),
            "quantization":     self.cmb_quant.currentData(),
            "ocr_prompt":       self.inp_prompt.text().strip(),
            "prompt_index":     self.cmb_prompt.currentIndex(),
            "auto_prompt":      self.chk_auto_prompt.isChecked(),
            "upscale_factor":   self.spn_up.value(),
            "sharpen":          self.chk_sharp.isChecked(),
            "enhance_contrast": self.chk_contr.isChecked(),
            "cache_dir":        self._saved.get("cache_dir", "model_storage"),
            "notes":            self.inp_notes.toPlainText(),
        }
        self._save(self.settings)
        self.accept()