"""OCR engines behind one interface: ``engine.read(rgb_image) -> list[OcrToken]``.

Both candidates are used pretrained, without fine-tuning (decision D030):
- ``EasyOcrEngine``: CRAFT text detector + CRNN recognizer, runs on PyTorch (shares the CUDA build
  already installed for the detector).
- ``PaddleOcrEngine``: PP-OCR (PaddleOCR 3.x), runs on PaddlePaddle. Installed in its own virtual
  environment so it cannot disturb PyTorch or OpenCV in the main one (see docs/text.md).
- ``RapidOcrEngine``: the same PP-OCR models converted to ONNX, run by ONNX Runtime through
  RapidOCR. It needs neither PaddlePaddle nor PyTorch, so it runs in the main environment next to
  the detector and logo stream (D037).
- ``NoOcrEngine``: reads nothing. Used when the text stream is switched off.

The heavy libraries are imported inside the constructors, so importing this module is cheap and
the rest of the project works when an engine is not installed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from plastisight.contracts import OcrToken


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _points_to_box(points) -> tuple[float, float, float, float] | None:
    """A polygon (list of x, y points) or an [x1, y1, x2, y2] row -> (x1, y1, x2, y2), or None."""
    arr = np.asarray(points, dtype=float)
    if arr.size == 4 and arr.ndim == 1:
        x1, y1, x2, y2 = arr.tolist()
    elif arr.ndim == 2 and arr.shape[1] == 2 and len(arr):
        x1, y1 = arr.min(axis=0).tolist()
        x2, y2 = arr.max(axis=0).tolist()
    else:
        return None
    x1, y1 = max(0.0, x1), max(0.0, y1)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class OcrEngine(ABC):
    """Reads text from an (H, W, 3) uint8 RGB image."""

    name: str = "base"

    @abstractmethod
    def read(self, image: np.ndarray) -> list[OcrToken]: ...

    def describe(self) -> dict:
        """Settings recorded in the experiment log."""
        return {"engine": self.name}


class NoOcrEngine(OcrEngine):
    name = "none"

    def read(self, image: np.ndarray) -> list[OcrToken]:
        return []


class EasyOcrEngine(OcrEngine):
    name = "easyocr"

    def __init__(
        self,
        languages: list[str] | tuple[str, ...] = ("en",),
        use_gpu: bool = False,
        model_dir: str | Path | None = None,
        decoder: str = "greedy",
        reader=None,
    ):
        self.languages = list(languages)
        self.use_gpu = use_gpu
        self.decoder = decoder
        if reader is None:
            import easyocr

            kwargs = {"gpu": use_gpu, "verbose": False}
            if model_dir is not None:
                Path(model_dir).mkdir(parents=True, exist_ok=True)
                kwargs["model_storage_directory"] = str(model_dir)
            reader = easyocr.Reader(self.languages, **kwargs)
        self._reader = reader

    def read(self, image: np.ndarray) -> list[OcrToken]:
        # EasyOCR's detector works on RGB arrays (its own file loader returns RGB).
        out = []
        for points, text, conf in self._reader.readtext(image, decoder=self.decoder):
            text = str(text).strip()
            if text:
                out.append(
                    OcrToken(text=text, confidence=_clip01(conf), box=_points_to_box(points))
                )
        return out

    def describe(self) -> dict:
        return {
            "engine": self.name,
            "languages": self.languages,
            "gpu": self.use_gpu,
            "decoder": self.decoder,
        }


def paddle_device(requested: str) -> str:
    """'auto' -> 'gpu:0' when PaddlePaddle was built with CUDA, otherwise 'cpu'. 'cuda' without a
    CUDA build is an error, so a run never claims hardware it did not use."""
    if requested in ("cpu", "mps"):
        return "cpu"  # PaddlePaddle has no Apple GPU backend
    import paddle

    if paddle.device.is_compiled_with_cuda():
        return "gpu:0"
    if requested == "cuda":
        raise RuntimeError("device='cuda' requested but this PaddlePaddle build has no CUDA")
    return "cpu"


def _result_field(res, key: str):
    """Read a field from a PaddleOCR 3.x result object (dict-like; older builds nest it)."""
    try:
        return res[key]
    except (KeyError, TypeError, IndexError):
        pass
    js = getattr(res, "json", None)
    if isinstance(js, dict):
        return js.get("res", js).get(key)
    return None


class PaddleOcrEngine(OcrEngine):
    name = "paddleocr"

    def __init__(
        self,
        lang: str = "en",
        device: str = "cpu",
        textline_orientation: bool = True,
        enable_mkldnn: bool = False,
        ocr=None,
    ):
        self.lang = lang
        self.device = device
        self.textline_orientation = textline_orientation
        self.enable_mkldnn = enable_mkldnn
        if ocr is None:
            from paddleocr import PaddleOCR

            ocr = PaddleOCR(
                lang=lang,
                device=device,
                # Document-page helpers are off: our crops are packaging, not scanned pages.
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=textline_orientation,
                # PaddlePaddle 3.3.0/3.3.1 crash in oneDNN on CPU ("ConvertPirAttribute2Runtime
                # Attribute not support"); turning oneDNN off avoids it (D036).
                enable_mkldnn=enable_mkldnn,
            )
        self._ocr = ocr

    def read(self, image: np.ndarray) -> list[OcrToken]:
        bgr = np.ascontiguousarray(image[:, :, ::-1])  # PaddleOCR expects OpenCV-style BGR arrays
        out = []
        for res in self._ocr.predict(bgr) or []:
            texts = _result_field(res, "rec_texts") or []
            scores = _result_field(res, "rec_scores")
            boxes = _result_field(res, "rec_boxes")
            if boxes is None or len(boxes) != len(texts):
                boxes = _result_field(res, "rec_polys")
            for i, text in enumerate(texts):
                text = str(text).strip()
                if not text:
                    continue
                conf = float(scores[i]) if scores is not None and i < len(scores) else 0.0
                box = _points_to_box(boxes[i]) if boxes is not None and i < len(boxes) else None
                out.append(OcrToken(text=text, confidence=_clip01(conf), box=box))
        return out

    def describe(self) -> dict:
        return {
            "engine": self.name,
            "lang": self.lang,
            "device": self.device,
            "textline_orientation": self.textline_orientation,
            "enable_mkldnn": self.enable_mkldnn,
        }


class RapidOcrEngine(OcrEngine):
    name = "rapidocr"

    def __init__(
        self,
        ocr_version: str = "PP-OCRv6",
        model_type: str = "medium",
        lang: str = "en",
        use_cls: bool = True,
        text_score: float = 0.1,
        det_limit_side_len: int = 736,
        det_limit_type: str = "min",
        threads: int = -1,
        use_dml: bool = False,
        det_model_type: str | None = None,
        rec_model_type: str | None = None,
        model_dir: str | Path | None = None,
        engine=None,
    ):
        # Detection and recognition sizes can differ (e.g. a small detector with a medium
        # recognizer); both default to model_type.
        det_model_type = det_model_type or model_type
        rec_model_type = rec_model_type or model_type
        self.last_timings: dict[str, float] = {}
        self.settings = {
            "ocr_version": ocr_version,
            "model_type": model_type,
            "det_model_type": det_model_type,
            "rec_model_type": rec_model_type,
            "lang": lang,
            "use_cls": use_cls,
            "det_limit_side_len": det_limit_side_len,
            "det_limit_type": det_limit_type,
            "threads": threads,
            "use_dml": use_dml,
        }
        if engine is None:
            from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

            params = {
                "Global.log_level": "warning",
                # RapidOCR drops results below 0.5 by default; the stream applies its own
                # text.min_token_confidence instead, so keep nearly everything here.
                "Global.text_score": text_score,
                "Global.use_cls": use_cls,
                "Det.ocr_version": OCRVersion(ocr_version),
                "Det.model_type": ModelType(det_model_type),
                "Det.lang_type": LangDet(lang),
                "Det.limit_side_len": det_limit_side_len,
                "Det.limit_type": det_limit_type,
                "Rec.ocr_version": OCRVersion(ocr_version),
                "Rec.model_type": ModelType(rec_model_type),
                "Rec.lang_type": LangRec(lang),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                # DirectML runs ONNX models on any DirectX 12 GPU (the RTX 2060) without CUDA
                # libraries, so it cannot disturb the PyTorch CUDA build (D038).
                "EngineConfig.onnxruntime.use_dml": use_dml,
            }
            if model_dir is not None:
                Path(model_dir).mkdir(parents=True, exist_ok=True)
                params["Global.model_root_dir"] = str(model_dir)
            engine = RapidOCR(params=params)
        self._engine = engine

    def read(self, image: np.ndarray) -> list[OcrToken]:
        # RapidOCR treats numpy arrays as OpenCV-style BGR.
        out = self._engine(np.ascontiguousarray(image[:, :, ::-1]))
        # Time per stage (text detection, orientation, recognition), in ms, for compare_ocr.py.
        elapse = list(getattr(out, "elapse_list", None) or [])
        self.last_timings = {
            f"{stage}_ms": float(sec) * 1000.0
            for stage, sec in zip(("det", "cls", "rec"), elapse, strict=False)
            if isinstance(sec, (int, float))
        }
        txts = getattr(out, "txts", None) or ()
        scores = getattr(out, "scores", None) or ()
        boxes = getattr(out, "boxes", None)
        tokens = []
        for i, text in enumerate(txts):
            text = str(text).strip()
            if not text:
                continue
            conf = float(scores[i]) if i < len(scores) else 0.0
            box = _points_to_box(boxes[i]) if boxes is not None and i < len(boxes) else None
            tokens.append(OcrToken(text=text, confidence=_clip01(conf), box=box))
        return tokens

    def describe(self) -> dict:
        try:
            import onnxruntime

            providers = onnxruntime.get_available_providers()
        except ImportError:
            providers = []
        return {"engine": self.name, **self.settings, "onnx_providers": providers}


def build_ocr_engine(
    text_cfg: dict, device: str = "auto", models_root: Path | None = None
) -> OcrEngine:
    """Create the engine named by ``text.engine``. ``device`` is the config preference
    ('auto', 'cuda', 'mps' or 'cpu'); each engine resolves it with its own library, because the
    PaddleOCR environment has no PyTorch."""
    engine = text_cfg["engine"]
    if engine == "none":
        return NoOcrEngine()
    if engine == "easyocr":
        e = text_cfg.get("easyocr", {})
        model_dir = e.get("model_dir")
        if model_dir is not None and models_root is not None:
            model_dir = models_root / model_dir
        from plastisight.device import pick_device

        # EasyOCR's GPU path is CUDA only; on the Mac it runs on the CPU.
        return EasyOcrEngine(
            languages=e.get("languages", ["en"]),
            use_gpu=pick_device(device) == "cuda",
            model_dir=model_dir,
            decoder=e.get("decoder", "greedy"),
        )
    if engine == "paddleocr":
        p = text_cfg.get("paddleocr", {})
        return PaddleOcrEngine(
            lang=p.get("lang", "en"),
            device=paddle_device(device),
            textline_orientation=p.get("textline_orientation", True),
            enable_mkldnn=p.get("enable_mkldnn", False),
        )
    if engine == "rapidocr":
        r = dict(text_cfg.get("rapidocr", {}))
        model_dir = r.pop("model_dir", None)
        if model_dir is not None and models_root is not None:
            model_dir = models_root / model_dir
        return RapidOcrEngine(model_dir=model_dir, **r)
    raise ValueError(
        f"unknown OCR engine {engine!r}; use 'easyocr', 'paddleocr', 'rapidocr' or 'none'"
    )
