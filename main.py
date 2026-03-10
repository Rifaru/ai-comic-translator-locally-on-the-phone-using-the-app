import sys, threading, queue, gc
import keyboard, cv2, mss
import numpy as np
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtCore import QObject, Signal, QThread

import config
from launcher import LauncherDialog
from screen_capture import SnippingWidget
from ui_result import ResultWindow
from ai_models import init_ocr, run_ocr, translate_text


class AppSignals(QObject):
    do_translate = Signal()
    do_quit      = Signal()
    do_settings  = Signal()


class TranslationWorker(QThread):
    finished = Signal(str, object) 

    def __init__(self):
        super().__init__()
        self.q = queue.Queue()

    def run(self):
        while True:
            task = self.q.get()
            if task is None:
                break
            img_rgb, bbox = task
            try:
                text = run_ocr(img_rgb)
                if not text or not text.strip():
                    self.finished.emit("❌ Текст не найден", bbox)
                else:
                    self.finished.emit(translate_text(text), bbox)
            except Exception as e:
                self.finished.emit(f"❌ Ошибка: {e}", bbox)
            finally:
                gc.collect()

    def stop(self):
        self.q.put(None)
        self.wait(3000)


class ReloadWorker(QThread):
    done = Signal(str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def run(self):
        try:
            init_ocr(self.settings)
            self.done.emit(f"✅ Модель загружена: {self.settings['model_path']}")
        except Exception as e:
            self.done.emit(f"❌ Ошибка загрузки: {e}")
        finally:
            gc.collect()


class AppController:
    def __init__(self, ocr_settings: dict):
        self.settings = ocr_settings
        self.app = QApplication.instance()
        self.app.setQuitOnLastWindowClosed(False)

        self.sig    = AppSignals()
        self.snip   = SnippingWidget()
        self.result = ResultWindow()

        self.sig.do_translate.connect(self.snip.start_snipping)
        self.sig.do_quit.connect(self._quit)
        self.sig.do_settings.connect(self._open_settings)
        self.snip.on_completed.connect(self._on_snip)

        self.worker = TranslationWorker()
        self.worker.finished.connect(self._on_result)
        self.worker.start()

        self._reload = None
        threading.Thread(target=self._keys, daemon=True).start()

    def _keys(self):
        try:
            keyboard.add_hotkey(config.HOTKEY_TRANSLATE, lambda: self.sig.do_translate.emit())
            keyboard.add_hotkey(config.HOTKEY_QUIT, lambda: self.sig.do_quit.emit())
            keyboard.add_hotkey(config.HOTKEY_SETTINGS, lambda: self.sig.do_settings.emit())
            keyboard.wait()
        except Exception as e:
            print(f"⚠️ Горячие клавиши: {e}")

    def _quit(self):
        self.worker.stop()
        self.app.quit()

    def _open_settings(self):
        if self._reload and self._reload.isRunning():
            return
        dlg = LauncherDialog()
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.settings:
            self.settings = dlg.settings
            self.result.set_text("🔄 Загрузка новой модели…")
            self._reload = ReloadWorker(self.settings)
            self._reload.done.connect(lambda m: self.result.set_text(m))
            self._reload.start()

    def _on_snip(self, bboxes):
        self.snip.hide()
        self.app.processEvents()

        try:
            with mss.mss() as sct:
                raw = np.array(sct.grab(bboxes["physical"]))
        except Exception as e:
            self.result.set_text(f"❌ Ошибка захвата: {e}")
            return

        # Изображение больше не проходит двойную предобработку, 
        # всю работу с апскейлом и фильтрами делает ocr_engine.py
        img_rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
        self.result.set_text("⏳ Распознавание…", bboxes["logical"])
        self.worker.q.put((img_rgb, bboxes["logical"]))

    def _on_result(self, text, bbox):
        self.result.set_text(text, bbox)


def main():
    app = QApplication(sys.argv)
    dlg = LauncherDialog()
    if dlg.exec() != QDialog.DialogCode.Accepted or dlg.settings is None:
        sys.exit(0)

    settings = dlg.settings
    print("🔄 Загрузка OCR-модели…")
    init_ocr(settings)

    ctrl = AppController(settings)
    print("═" * 50)
    print("💎  Переводчик АКТИВЕН")
    print(f"   Модель  : {settings['model_path']}")
    print(f"   Устр-во : {settings['device']}")
    print(f"   {config.HOTKEY_TRANSLATE:17s} — перевести")
    print(f"   {config.HOTKEY_SETTINGS:17s} — настройки")
    print(f"   {config.HOTKEY_QUIT:17s} — выход")

    try:
        from api_server import run_api_server_in_thread
        run_api_server_in_thread()
    except Exception:
        pass

    sys.exit(app.exec())


if __name__ == "__main__":
    main()