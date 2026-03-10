import requests, re, threading
import config
from ocr_engine import OCREngine

_engine: OCREngine | None = None
_ocr_lock = threading.Lock()
_session = requests.Session()

def init_ocr(settings: dict):
    global _engine
    with _ocr_lock:
        _engine = OCREngine(settings)

def run_ocr(img_rgb_array) -> str:
    if _engine is None:
        raise RuntimeError("OCR engine не инициализирован — вызовите init_ocr()")
    
    with _ocr_lock:
        return _engine.run_ocr(img_rgb_array)

def translate_text(text: str) -> str:
    payload = {
        "messages":[
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user",   "content": text},
        ],
        "temperature": getattr(config, 'TEMPERATURE', 0.2),
        "max_tokens":  getattr(config, 'MAX_TOKENS', 1024),
        "top_p":       getattr(config, 'TOP_P', 0.9),
        "top_k":       getattr(config, 'TOP_K', 40),
    }
    try:
        r = _session.post(config.KOBOLD_URL, json=payload, timeout=60)
        r.raise_for_status()
        ans = r.json()["choices"][0]["message"]["content"].strip()
        return re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()
    except Exception as e:
        return f"Ошибка AI: {e}"