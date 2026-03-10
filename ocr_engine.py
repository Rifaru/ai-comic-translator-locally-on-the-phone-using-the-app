import os
import re
import gc
import importlib
import traceback
from typing import Optional, Union
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageStat
import warnings

warnings.filterwarnings("ignore")

class ComicImagePreprocessor:
    def __init__(self, settings: dict):
        self.upscale_factor   = settings.get("upscale_factor", 1.5)
        self.sharpen          = settings.get("sharpen", True)
        self.enhance_contrast = settings.get("enhance_contrast", True)
        self.denoise          = settings.get("denoise", True)
        self.binarize         = settings.get("binarize", False)
        self.binarize_thresh  = settings.get("binarize_threshold", 140)
        self.pad_pixels       = settings.get("pad_pixels", 16)
        self.max_dimension    = settings.get("max_dimension", 1920)
        self.mode             = settings.get("preprocess_mode", "auto")

    def process(self, image: Image.Image) -> Image.Image:
        if self.mode == "raw":
            return image.convert("RGB")

        image = image.convert("RGB")

        if self.mode == "auto":
            self.mode = self._detect_mode(image)

        image = self._limit_size(image)
        image = self._upscale(image)

        if self.enhance_contrast:
            image = self._enhance_contrast(image)
        if self.sharpen:
            image = self._sharpen(image)
        if self.denoise:
            image = self._denoise(image)
        if self.binarize:
            image = self._binarize(image)

        # ФИКС: Всегда выравниваем размер под кратность патчей (28 пикселей).
        # Это ИСКЛЮЧАЕТ перекомпиляцию шейдеров OpenVINO на Intel iGPU, 
        # предотвращая зависания на 6 секунд.
        image = self._pad_and_align(image)

        return image

    @staticmethod
    def _detect_mode(image: Image.Image) -> str:
        stat = ImageStat.Stat(image)
        avg_std = sum(stat.stddev[:3]) / 3
        return "game" if avg_std > 75 else "comic"

    def _limit_size(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if max(w, h) <= self.max_dimension:
            return img
        ratio = self.max_dimension / max(w, h)
        return img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

    def _upscale(self, img: Image.Image) -> Image.Image:
        if self.upscale_factor <= 1.0:
            return img
        w, h = img.size
        new_w, new_h = int(w * self.upscale_factor), int(h * self.upscale_factor)
        if max(new_w, new_h) > self.max_dimension:
            return img
        return img.resize((new_w, new_h), Image.LANCZOS)

    def _enhance_contrast(self, img: Image.Image) -> Image.Image:
        if self.mode == "comic":
            img = ImageOps.autocontrast(img, cutoff=1)
            img = ImageEnhance.Contrast(img).enhance(1.6)
        else:
            img = ImageEnhance.Contrast(img).enhance(1.3)
            img = ImageEnhance.Brightness(img).enhance(1.1)
        return img

    def _sharpen(self, img: Image.Image) -> Image.Image:
        if self.mode == "comic":
            img = img.filter(ImageFilter.SHARPEN)
        return img.filter(ImageFilter.SHARPEN)

    @staticmethod
    def _denoise(img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.MedianFilter(size=3))

    def _binarize(self, img: Image.Image) -> Image.Image:
        gray = img.convert("L")
        return gray.point(lambda x: 255 if x > self.binarize_thresh else 0, "1").convert("RGB")

    def _pad_and_align(self, img: Image.Image) -> Image.Image:
        p = self.pad_pixels
        w = img.width + 2 * p
        h = img.height + 2 * p
        
        # Qwen2-VL использует патчи 28x28, SmolVLM 14x14. Кратность 28 идеальна для обоих.
        patch_size = 28
        new_w = ((w + patch_size - 1) // patch_size) * patch_size
        new_h = ((h + patch_size - 1) // patch_size) * patch_size
        
        if new_w == img.width and new_h == img.height and p == 0:
            return img

        new = Image.new("RGB", (new_w, new_h), (255, 255, 255))
        offset_x = (new_w - img.width) // 2
        offset_y = (new_h - img.height) // 2
        new.paste(img, (offset_x, offset_y))
        return new


class TextRegionDetector:
    def __init__(self, min_area_ratio: float = 0.005, max_regions: int = 30):
        self.min_area_ratio = min_area_ratio
        self.max_regions    = max_regions

    def detect_bubbles(self, image: Image.Image) -> list[dict]:
        arr = np.array(image.convert("L"))
        h, w = arr.shape
        binary = (arr > 200).astype(np.uint8)
        regions = self._find_regions(binary, min_area=int(h * w * self.min_area_ratio))

        results =[]
        for (y1, x1, y2, x2) in regions[:self.max_regions]:
            y1, x1 = max(0, y1 - 5), max(0, x1 - 5)
            y2, x2 = min(h, y2 + 5), min(w, x2 + 5)
            crop = image.crop((x1, y1, x2, y2))
            results.append({"bbox": (x1, y1, x2, y2), "crop": crop, "confidence": float(np.mean(arr[y1:y2, x1:x2] > 200))})
        results.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        return results

    @staticmethod
    def _find_regions(binary: np.ndarray, min_area: int) -> list[tuple]:
        h, w = binary.shape
        visited = np.zeros_like(binary, dtype=bool)
        regions =[]
        step = max(1, min(h, w) // 100)

        for sy in range(0, h, step):
            for sx in range(0, w, step):
                if binary[sy, sx] == 0 or visited[sy, sx]: continue
                queue = [(sy, sx)]
                visited[sy, sx] = True
                min_y, min_x, max_y, max_x, area = sy, sx, sy, sx, 0

                while queue:
                    cy, cx = queue.pop()
                    area += 1
                    min_y, min_x = min(min_y, cy), min(min_x, cx)
                    max_y, max_x = max(max_y, cy), max(max_x, cx)

                    for dy, dx in[(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and binary[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))
                    if area > min_area * 50: break

                if area >= min_area:
                    bw, bh = max_x - min_x, max_y - min_y
                    if max(bw, bh) / (min(bw, bh) + 1) < 10:
                        regions.append((min_y, min_x, max_y, max_x))
        return regions


PROMPTS = {
    "comic": {
        "got_ocr":  "OCR: ",
        "qwen2vl":  "This is a comic book page. Read ALL text in every speech bubble, caption box, and sound effect. Output each bubble's text on a new line. Preserve the reading order (top‑to‑bottom, right‑to‑left for manga). Include onomatopoeia (sound effects). Output ONLY the text, nothing else.",
        "smolvlm":  "Extract every piece of text from this comic panel: dialogue in speech bubbles, narration boxes, sound effects, and any signs or labels. Output only the extracted text, one bubble per line.",
        "florence": "<OCR>",
        "generic":  "Read all text in this comic image including speech bubbles, captions, and sound effects. Output only the text.",
    },
    "game": {
        "got_ocr":  "OCR: ",
        "qwen2vl":  "This is a screenshot from a video game. Extract ALL visible text: dialogue boxes, subtitles, menu items, HUD elements, item names, damage numbers, and any on‑screen text. Output only the text content.",
        "smolvlm":  "Extract all text visible in this game screenshot: dialogues, menus, UI labels, subtitles, notifications. Output only the extracted text.",
        "florence": "<OCR>",
        "generic":  "Extract all visible text from this game screenshot including dialogues, menus, and UI elements.",
    },
}

class OCREngine:
    _OV_CLASSES =["OVModelForVisualCausalLM", "OVModelForVision2Seq"]

    def __init__(self, settings: dict):
        self.model_path   = settings["model_path"]
        self.device       = settings.get("device", "GPU")
        self.cache_dir    = settings.get("cache_dir", "model_storage")
        self.quantization = settings.get("quantization", "int4")
        self.content_mode = settings.get("content_mode", "auto")
        self._custom_prompt = settings.get("ocr_prompt", None)

        self.detect_bubbles    = settings.get("detect_bubbles", False)
        self.bubble_min_area   = settings.get("bubble_min_area_ratio", 0.005)
        self.bubble_max_regions = settings.get("bubble_max_regions", 30)

        self.preprocessor = ComicImagePreprocessor(settings)
        self.region_detector = TextRegionDetector(min_area_ratio=self.bubble_min_area, max_regions=self.bubble_max_regions)

        self.model, self.processor, self.tokenizer = None, None, None
        self._arch = "generic"
        self._detect_architecture()

        if self._arch == "got_ocr" and "GPU" in self.device.upper():
            print("⚠️[GOT-OCR] Intel Iris Xe не поддерживает эту архитектуру (CISA bug). Принудительно переключаю на CPU.")
            self.device = "CPU"

        self._load()

    def _detect_architecture(self):
        p = self.model_path.lower().replace("-", "_").replace(" ", "_")
        arch_map = {"got_ocr": ["got_ocr", "gotocr"], "qwen2vl": ["qwen2_vl", "qwen2vl"], "smolvlm":["smolvlm", "smollm", "idefics"], "florence": ["florence"]}
        for arch, keys in arch_map.items():
            if any(k in p for k in keys):
                self._arch = arch; return
        self._arch = "generic"

    def _get_prompt(self, content_mode: str) -> str:
        if self._custom_prompt: return self._custom_prompt
        return PROMPTS.get(content_mode, PROMPTS["comic"]).get(self._arch, PROMPTS["comic"]["generic"])

    def _cache_path(self) -> str:
        safe = re.sub(r'[/\\:*?"<>|]', "_", self.model_path)
        return os.path.join(self.cache_dir, f"{safe}_ov_{self.quantization}")

    @staticmethod
    def _has_xml(path: str) -> bool:
        if not os.path.isdir(path): return False
        return any(f.endswith(".xml") for _, _, files in os.walk(path) for f in files)

    def _get_ov_class(self, cls_name: str):
        for mod_name in["optimum.intel", "optimum.intel.openvino"]:
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, cls_name): return getattr(mod, cls_name)
            except ImportError: pass
        return None

    def _try_load(self, path: str, *, export: bool = False):
        errors =[]
        
        # ФИКС: Директория для кэша скомпилированных GPU шейдеров.
        # OpenVINO перестанет компилировать шейдеры с нуля при смене размера.
        ov_cache_dir = os.path.join(self.cache_dir, "ov_compiled_kernels")
        os.makedirs(ov_cache_dir, exist_ok=True)
        
        for cls_name in self._OV_CLASSES:
            cls = self._get_ov_class(cls_name)
            if cls is None: continue
            try:
                kw = dict(
                    device=self.device, 
                    trust_remote_code=True,
                    ov_config={"CACHE_DIR": ov_cache_dir}
                )
                if export:
                    kw["export"] = True
                    if self.quantization in ("int4", "int8"):
                        from optimum.intel import OVWeightQuantizationConfig
                        kw["quantization_config"] = OVWeightQuantizationConfig(bits=4 if self.quantization == "int4" else 8)
                model = cls.from_pretrained(path, **kw)
                model.compile()
                print(f"   ✅ Загружено: {cls_name}")
                return model
            except Exception as e:
                errors.append(f"  {cls_name}: {e}")
        raise RuntimeError(f"Не удалось загрузить «{path}»:\n" + "\n".join(errors))

    def _load_processor(self, path: str):
        from transformers import AutoProcessor, AutoTokenizer
        try: self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        except Exception: self.tokenizer = None
        try: return AutoProcessor.from_pretrained(path, trust_remote_code=True)
        except Exception: return AutoProcessor.from_pretrained(path)

    def _load(self):
        src, cache = self.model_path, self._cache_path()
        print(f"   🏗️  Архитектура: {self._arch}\n   📂 Источник:    {src}")

        if self._has_xml(src):
            self.model, self.processor = self._try_load(src), self._load_processor(src)
        elif self._has_xml(cache):
            print(f"   💾 Загрузка из кеша: {cache}")
            self.model, self.processor = self._try_load(cache), self._load_processor(cache)
        else:
            print("   🔄 Экспорт в OpenVINO…")
            try: self.model = self._try_load(src, export=False)
            except Exception: self.model = self._try_load(src, export=True)
            os.makedirs(cache, exist_ok=True)
            self.model.save_pretrained(cache)
            self.processor = self._load_processor(src)
            self.processor.save_pretrained(cache)
            print(f"   💾 Кеш сохранён: {cache}")
        print(f"🟢 OCR готов | Устройство: {self.device} | Режим: {self.content_mode}")

    def run_ocr(self, img_input: Union[np.ndarray, Image.Image, str, Path], content_mode: Optional[str] = None) -> str:
        image = self._to_pil(img_input)
        mode = content_mode or self.content_mode
        if mode == "auto": mode = self.preprocessor._detect_mode(image)
        self.preprocessor.mode = mode

        if self.detect_bubbles and mode == "comic":
            return self._ocr_with_bubbles(image, mode)
        return self._ocr_single(self.preprocessor.process(image), mode)

    def run_ocr_batch(self, images: list, content_mode: Optional[str] = None) -> list[str]:
        results =[]
        for img in images:
            try: results.append(self.run_ocr(img, content_mode))
            except Exception as e:
                print(f"⚠️ Ошибка в batch OCR: {e}")
                results.append("")
            gc.collect()
        return results

    def _ocr_with_bubbles(self, image: Image.Image, mode: str) -> str:
        regions = self.region_detector.detect_bubbles(image)
        if not regions: return self._ocr_single(self.preprocessor.process(image), mode)
        
        texts =[]
        for region in regions:
            text = self._ocr_single(self.preprocessor.process(region["crop"]), mode)
            if text.strip(): texts.append(text.strip())
        return "\n\n".join(texts)

    def _ocr_single(self, image: Image.Image, mode: str) -> str:
        prompt = self._get_prompt(mode)
        dispatch = {"got_ocr": self._run_got_ocr, "qwen2vl": self._run_qwen2vl, "smolvlm": self._run_smolvlm, "florence": self._run_florence}
        runner = dispatch.get(self._arch, self._run_generic)

        try: text = runner(image, prompt)
        except Exception as e:
            print(f"⚠️ Ошибка [{self._arch}]: {e}")
            try: text = self._run_generic(image, prompt)
            except Exception: return ""
        return self._clean_output(text, mode)

    @staticmethod
    def _to_pil(img_input) -> Image.Image:
        if isinstance(img_input, Image.Image): return img_input.convert("RGB")
        if isinstance(img_input, np.ndarray): return Image.fromarray(img_input).convert("RGB")
        if isinstance(img_input, (str, Path)): return Image.open(str(img_input)).convert("RGB")
        raise TypeError(f"Неподдерживаемый тип: {type(img_input)}")

    def _run_got_ocr(self, image: Image.Image, prompt: str) -> str:
        tokenizer = self.tokenizer or self.processor
        inputs = self.processor(images=image, return_tensors="pt")
        if "input_ids" not in inputs and tokenizer is not None:
            text_enc = tokenizer(prompt, return_tensors="pt")
            inputs.update({"input_ids": text_enc["input_ids"], "attention_mask": text_enc.get("attention_mask")})
        inputs = {k: v for k, v in inputs.items() if v is not None}
        out = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        prompt_len = inputs.get("input_ids", out[:, :0]).shape[1]
        return tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)

    def _run_qwen2vl(self, image: Image.Image, prompt: str) -> str:
        try: prompt_text = self.processor.apply_chat_template([{"role": "user", "content":[{"type": "image", "image": image}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
        except Exception: prompt_text = f"<image>\n{prompt}"
        inputs = self.processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=1536, do_sample=False)
        result = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return self._run_generic(image, prompt) if self._looks_like_coordinates(result) else result

    def _run_smolvlm(self, image: Image.Image, prompt: str) -> str:
        try: prompt_text = self.processor.apply_chat_template([{"role": "user", "content":[{"type": "image"}, {"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
        except Exception: prompt_text = f"<image>\n{prompt}"
        inputs = self.processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=1536, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def _run_florence(self, image: Image.Image, prompt: str) -> str:
        inputs = self.processor(text="<OCR>", images=image, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=1024)
        return re.sub(r"<[^>]+>", "", self.processor.batch_decode(out, skip_special_tokens=True)[0])

    def _run_generic(self, image: Image.Image, prompt: str) -> str:
        p_text = prompt if "<image>" in prompt else f"<image>\n{prompt}"
        inputs = self.processor(text=p_text, images=image, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        if "input_ids" in inputs: out = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(out, skip_special_tokens=True)[0]

    @staticmethod
    def _looks_like_coordinates(text: str) -> bool:
        if not text or len(text.strip()) < 3: return True
        clean = re.sub(r"\s", "", text)
        return len("".join(re.findall(r"\(\d+[,.]\d+\)", text))) / len(clean) > 0.5 if clean else True

    @staticmethod
    def _clean_output(text: str, mode: str = "comic") -> str:
        if not text: return ""
        text = re.sub(r"<[^>]+>|\[/?[A-Z_]+\]", "", text)
        text = re.sub(r"^\s*\(\d+,\d+\)(?:,\s*\(\d+,\d+\))*\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        if mode == "comic":
            text = re.sub(r"(?i)^.*?(?:speech bubble|caption|text box|panel|says?)[:\s]*", "", text)
            text = re.sub(r"(?i)^in this (?:comic|manga|image).*?\n", "", text)
        elif mode == "game":
            text = re.sub(r"(?i)^.*?(?:screenshot shows|the text reads)[:\s]*", "", text)
        return "\n".join(line for line in[" ".join(l.split()) for l in text.split("\n")] if line.strip()).strip()

    def unload(self):
        del self.model, self.processor, self.tokenizer
        self.model, self.processor, self.tokenizer = None, None, None
        gc.collect()
        print("🔴 Модель выгружена.")