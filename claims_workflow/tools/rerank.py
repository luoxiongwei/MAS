from pathlib import Path
from threading import Lock


MODEL = "BAAI/bge-reranker-v2-m3-int8"
_LOCK = Lock()


class LocalReranker:
    def __init__(self, model_dir: Path):
        self.cache = model_dir.parent / "reranker-cache"
        self.encoder = None

    def rank(self, query, candidates):
        if len(candidates) < 2:
            return None
        with _LOCK:
            if not self.cache.is_dir():
                return None
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                from onnxruntime.capi.onnxruntime_pybind11_state import Fail, RuntimeException
            except ImportError:
                return None
            try:
                if self.encoder is None:
                    self.encoder = TextCrossEncoder(MODEL, cache_dir=str(self.cache), threads=1,
                                                    local_files_only=True)
                scores = tuple(self.encoder.rerank(query, candidates, batch_size=2))
                if len(scores) != len(candidates):
                    return None
                return sorted(range(len(scores)), key=lambda index: -scores[index])
            except (OSError, RuntimeError, ValueError, Fail, RuntimeException, MemoryError):
                return None
