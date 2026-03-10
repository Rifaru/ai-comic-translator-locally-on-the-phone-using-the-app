import threading
import cv2
import numpy as np
import socket
from flask import Flask, request, jsonify
import logging

from ai_models import run_ocr, translate_text

app = Flask(__name__)
ocr_lock = threading.Lock()

log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('192.168.43.1', 80))
        ip = s.getsockname()[0]
    except Exception:
        try:
            s.connect(('8.8.8.8', 80))
            ip = s.getsockname()[0]
        except Exception:
            ip = '127.0.0.1'
    finally:
        s.close()
    return ip

@app.route('/translate', methods=['POST'])
def translate_image():
    file = request.files.get('file')
    if not file:
        return jsonify({"status": "error", "message": "Файл не найден"}), 400

    try:
        in_memory_file = file.read()
        np_img = np.frombuffer(in_memory_file, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
        if img is None:
             return jsonify({"status": "error", "message": "Ошибка формата"}), 400
             
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        with ocr_lock:
            text = run_ocr(img_rgb)
            if not text or not text.strip():
                return jsonify({"status": "success", "translated": "❌ Текст не найден"})
            translated = translate_text(text)
        
        return jsonify({"status": "success", "translated": translated})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

def run_api_server_in_thread():
    def start():
        port = 5005
        local_ip = get_local_ip()
        print("\n" + "═"*60)
        print("📱 ЛОКАЛЬНЫЙ СЕРВЕР АКТИВИРОВАН")
        print(f"📍 ВАШ ЛОКАЛЬНЫЙ IP: {local_ip}")
        print(f"🔗 Ссылка для телефона: http://{local_ip}:{port}/translate")
        print("═"*60 + "\n")
        app.run(host='0.0.0.0', port=port, use_reloader=False)

    thread = threading.Thread(target=start, daemon=True)
    thread.start()

if __name__ == "__main__":
    print("Запускайте через main.py")