import re
from functools import partial
from importlib.metadata import version
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from claims_workflow.tools.frontend_tools import Block, Parsed, ToolContext, ToolFailure
from claims_workflow.paths import DATA_DIR

BGE_M3 = "BAAI/bge-m3"
SMALL_BGE = "BAAI/bge-small-zh-v1.5"


class DoclingParser:
    def __init__(self, *, model_dir: Path | None = None, timeout: float = 90):
        self.model_dir = model_dir
        self.timeout = timeout
        self._converter = None

    def __call__(self, path: Path, document_id: str) -> Parsed:
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
            from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
        except ImportError as error:
            raise ToolFailure("tool_unavailable", "Docling 或解析依赖未安装。") from error

        try:
            if self._converter is None:
                options = PdfPipelineOptions(
                    artifacts_path=self.model_dir, document_timeout=self.timeout,
                    do_ocr=True, ocr_options=RapidOcrOptions(lang=["ch"]),
                )
                self._converter = DocumentConverter(format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
                })
            result = self._converter.convert(path, raises_on_error=False, max_num_pages=500)
            status = result.status.value
            if status not in {"success", "partial_success"}:
                raise ToolFailure("parse_failed", f"Docling 未能解析附件（{status}）。")
            blocks = []
            for item, _ in result.document.iterate_items():
                text = getattr(item, "text", "")
                if not text and item.label.value == "table":
                    text = item.export_to_markdown(doc=result.document)
                if not text.strip():
                    continue
                provenance = item.prov[0] if item.prov else None
                box = provenance.bbox if provenance else None
                if box and getattr(box.coord_origin, "value", "") == "BOTTOMLEFT":
                    page = result.document.pages.get(provenance.page_no)
                    box = box.to_top_left_origin(page.size.height) if page else None
                blocks.append(Block(text=text, label=item.label.value,
                                    page=provenance.page_no if provenance else None,
                                    bbox=(box.l, box.t, box.r, box.b) if box else None))
            gaps = []
            if status == "partial_success":
                gaps.append(f"附件 {document_id} 部分解析，覆盖范围待核查。")
            low_pages = []
            for page, score in result.confidence.pages.items():
                if score.ocr_score < 0.8:
                    low_pages.append(page)
                    gaps.append(f"附件 {document_id} 第 {page} 页 OCR 置信度偏低。")
            if not blocks:
                gaps.append(f"附件 {document_id} 未提取到正文。")
            return Parsed(document_id=document_id, blocks=tuple(blocks), gaps=tuple(gaps),
                          parser_version=version("docling"), low_confidence_pages=tuple(low_pages))
        except (OSError, RuntimeError) as error:
            raise ToolFailure("parse_unavailable", "Docling 或本地模型暂时不可用。") from error


class LocalDocumentParser:
    """Use native OCR for images and preserve PDF text when layout weights are unavailable."""

    def __init__(self, *, model_dir: Path | None = None, progress=None, low_memory=False):
        self.layout = DoclingParser(model_dir=model_dir)
        self._ocr = None
        self.progress = progress
        self.low_memory = low_memory

    def ocr(self, image, page, scale=1.0):
        try:
            import numpy as np
            from rapidocr import RapidOCR
            from rapidocr.inference_engine.onnxruntime.main import ONNXRuntimeError
        except ImportError as error:
            raise ToolFailure("ocr_unavailable", "OCR 运行依赖未安装。") from error

        try:
            if self._ocr is None:
                options = {"Global.max_side_len": 1280, "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                           "EngineConfig.onnxruntime.inter_op_num_threads": 1} if self.low_memory else None
                self._ocr = RapidOCR(params=options)
            result = self._ocr(np.asarray(image.convert("RGB")), use_cls=False)
        except (OSError, RuntimeError, ValueError, MemoryError, ONNXRuntimeError) as error:
            raise ToolFailure("ocr_unavailable", "RapidOCR 或本地识别模型暂时不可用。") from error
        blocks = []
        for box, text in zip(result.boxes if result.boxes is not None else (), result.txts or (), strict=True):
            xs, ys = box[:, 0], box[:, 1]
            blocks.append(Block(text=text, label="ocr", page=page,
                                bbox=tuple(float(value) / scale for value in (min(xs), min(ys), max(xs), max(ys)))))
        return blocks, any(score < 0.8 for score in (result.scores or ()))

    def __call__(self, path: Path, document_id: str) -> Parsed:
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            from PIL import Image

            try:
                with Image.open(path) as image:
                    blocks, low_confidence = self.ocr(image, 1)
            except (OSError, Image.DecompressionBombError) as error:
                raise ToolFailure("parse_failed", "图片无法读取。") from error
            gaps = () if blocks and not low_confidence else (f"附件 {document_id} 图片识别覆盖不足。",)
            return Parsed(document_id=document_id, blocks=tuple(blocks), gaps=gaps,
                          parser_version=f"rapidocr/{version('rapidocr')}")

        is_pdf = path.suffix.lower() == ".pdf"
        if is_pdf and self.low_memory:
            try:
                return self.pdf_without_layout(path, document_id)
            finally:
                self._ocr = None
        try:
            parsed = self.layout(path, document_id)
        except ToolFailure as error:
            if not is_pdf or error.code not in {"parse_unavailable", "parse_failed"}:
                raise
            return self.pdf_without_layout(path, document_id)
        if not is_pdf:
            return parsed

        return self.pdf_without_layout(path, document_id, layout=parsed)

    def pdf_without_layout(self, path: Path, document_id: str, *, layout: Parsed | None = None,
                           known_blank_pages=frozenset()) -> Parsed:
        from pypdfium2 import PdfDocument, PdfiumError

        blocks_by_page = {}
        low_pages = set(layout.low_confidence_pages if layout else ())
        if layout:
            for block in layout.blocks:
                if block.page is not None and block.text.strip():
                    blocks_by_page.setdefault(block.page, []).append(block)
        gaps = []
        attempted = []
        try:
            with PdfDocument(path) as document:
                total_pages = len(document)
                if total_pages > 500:
                    raise ToolFailure("page_limit", "单份 PDF 超过 500 页的解析上限。")
                for number in range(1, total_pages + 1):
                    if number in blocks_by_page and number not in low_pages:
                        continue
                    attempted.append(number)
                    page = document[number - 1]
                    try:
                        text_page = page.get_textpage()
                        try:
                            content = text_page.get_text_range().strip()
                        finally:
                            text_page.close()
                        if content:
                            blocks_by_page[number] = [Block(text=content, page=number)]
                            low_pages.discard(number)
                            continue
                        if number in known_blank_pages:
                            continue
                        bitmap = page.render(scale=2)
                        try:
                            recognized, low = self.ocr(bitmap.to_pil(), number, scale=2)
                        except ToolFailure as error:
                            gaps.append(f"第 {number} 页无法 OCR：{error}")
                            continue
                        finally:
                            bitmap.close()
                        if recognized and (not low or number not in blocks_by_page):
                            blocks_by_page[number] = recognized
                        if recognized and low:
                            low_pages.add(number)
                        elif recognized:
                            low_pages.discard(number)
                    finally:
                        page.close()
                        if self.progress is not None:
                            self.progress(number, total_pages)
        except PdfiumError as error:
            raise ToolFailure("parse_failed", "PDF 无法读取，可能损坏或加密。") from error
        missing = tuple(number for number in range(1, total_pages + 1) if number not in blocks_by_page)
        low = tuple(sorted(number for number in low_pages if number in blocks_by_page and 1 <= number <= total_pages))
        if attempted:
            gaps.append(f"附件 {document_id} 有 {len(attempted)} 页经过 PDF 文本/OCR 后备解析，版式和表格结构待核。")
        if missing:
            gaps.append(f"附件 {document_id} {total_pages} 页中有 {len(missing)} 页未提取到文本，"
                        f"PDF 页码：{', '.join(map(str, missing))}。")
        if low:
            gaps.append(f"附件 {document_id} OCR 置信度偏低的 PDF 页码：{', '.join(map(str, low))}。")
        if layout and not attempted:
            gaps.extend(layout.gaps)
        blocks = tuple(block for number in range(1, total_pages + 1) for block in blocks_by_page.get(number, ()))
        parser_version = layout.parser_version if layout and not attempted else f"pypdfium2/{version('pypdfium2')}"
        if layout and attempted:
            parser_version = f"{layout.parser_version}+{parser_version}"
        return Parsed(document_id=document_id, blocks=blocks, gaps=tuple(gaps), parser_version=parser_version,
                      total_pages=total_pages, missing_pages=missing, low_confidence_pages=low)


class BgeM3Dense:
    def __init__(self, *, cache_dir: Path | None = None, model_dir: Path | None = None, offline: bool = True):
        onnx_path = model_dir / "model_int8.onnx" if model_dir else None
        self._onnx = None
        self.variant = "pytorch"
        if onnx_path and onnx_path.is_file():
            import onnxruntime as ort
            from tokenizers import Tokenizer

            try:
                self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
                self._tokenizer.enable_padding(pad_id=self._tokenizer.token_to_id("<pad>"), pad_token="<pad>")
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                self._onnx = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
            except Exception as error:
                raise ValueError("BGE-M3 ONNX 本地权重或 tokenizer 无法加载。") from error
            self.variant = "onnx-int8"
            return

        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        source = str(model_dir) if model_dir else BGE_M3
        settings = {"cache_dir": cache_dir, "local_files_only": offline, "trust_remote_code": False}
        self._tokenizer = AutoTokenizer.from_pretrained(source, **settings)
        self._model = AutoModel.from_pretrained(source, weights_only=True, **settings).eval()
        if self._model.config.hidden_size != 1024:
            raise ValueError("BGE-M3 编码器的向量维度应为 1024。")

    def embed(self, texts: list[str]):
        from claims_workflow.clause_tree import TOKEN_LIMIT

        def fits(text):
            tokens = self._tokenizer.encode(text)
            return len(tokens.ids if self._onnx else tokens) <= TOKEN_LIMIT

        def segments(text):
            if fits(text):
                yield text
                return
            middle = len(text) // 2
            boundary = max(text.rfind(char, len(text) // 4, middle) for char in "\n。；")
            split = boundary + 1 if boundary >= 0 else middle
            yield from segments(text[:split])
            yield from segments(text[split:])

        pending = []
        for text in texts:
            # At most four UTF-8 bytes per character, plus special tokens.
            if len(text) <= 2000 or fits(text):
                pending.append(text)
                continue
            yield from self._embed_batches(pending)
            pending.clear()
            vectors = list(self._embed_batches(list(segments(text))))
            total = [sum(column) for column in zip(*vectors, strict=True)]
            norm = sum(value * value for value in total) ** 0.5 or 1.0
            yield [value / norm for value in total]
        yield from self._embed_batches(pending)

    def _embed_batches(self, texts: list[str]):
        if self._onnx:
            import numpy as np

            for start in range(0, len(texts), 4):
                batch = self._tokenizer.encode_batch(texts[start:start + 4])
                if len(batch[0].ids) > 8192:
                    raise ValueError("合同子块超过 BGE-M3 输入上限。")
                inputs = {"input_ids": [entry.ids for entry in batch],
                          "attention_mask": [entry.attention_mask for entry in batch],
                          "token_type_ids": [entry.type_ids for entry in batch]}
                feed = {entry.name: np.asarray(inputs[entry.name], dtype=np.int64) for entry in self._onnx.get_inputs()}
                output_names = {entry.name for entry in self._onnx.get_outputs()}
                if "sentence_embedding" in output_names:
                    vectors = self._onnx.run(["sentence_embedding"], feed)[0]
                else:
                    vectors = self._onnx.run(["last_hidden_state"], feed)[0][:, 0]
                if vectors.ndim != 2 or vectors.shape[1] != 1024:
                    raise ValueError("BGE-M3 编码器的向量维度应为 1024。")
                yield from (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)).tolist()
            return

        torch = self._torch
        for start in range(0, len(texts), 8):
            batch = self._tokenizer(texts[start:start + 8], padding=True, truncation=False, return_tensors="pt")
            if batch["input_ids"].shape[1] > 8192:
                raise ValueError("合同子块超过 BGE-M3 输入上限。")
            with torch.inference_mode():
                encoded = self._model(**batch).last_hidden_state[:, 0]
                yield from torch.nn.functional.normalize(encoded, p=2, dim=1).tolist()


class QdrantIndexer:
    def __init__(self, client, dense, sparse, *, collection="claim_clause_children_bge_m3_v1", dense_model=BGE_M3):
        self.client = client
        self.dense = dense
        self.sparse = sparse
        self.collection = collection
        self.dense_model = dense_model

    @staticmethod
    def local_bm25(cache_dir=None, sparse_model_dir=None):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name="Qdrant/bm25", cache_dir=cache_dir, disable_stemmer=True,
                                   specific_model_path=str(sparse_model_dir or Path(__file__).parents[1]),
                                   local_files_only=True)

    @classmethod
    def local_models(cls, client, *, cache_dir: Path | None = None, dense_model_dir: Path | None = None,
                     sparse_model_dir: Path | None = None, offline: bool = False, dense_model: str = BGE_M3):
        if dense_model == BGE_M3:
            dense = BgeM3Dense(cache_dir=cache_dir, model_dir=dense_model_dir, offline=offline)
            return cls(client, dense, cls.local_bm25(cache_dir, sparse_model_dir))
        if dense_model != SMALL_BGE:
            raise ValueError("未配置该本地嵌入模型。")
        from fastembed import TextEmbedding

        model_parent = dense_model_dir.parent if dense_model_dir else DATA_DIR / "models"
        dense = TextEmbedding(model_name=SMALL_BGE, cache_dir=str(model_parent / "case-small-cache"),
                              local_files_only=True, threads=2)
        dense.variant = "fastembed-onnx"
        dense.embed = partial(dense.embed, batch_size=1)
        return cls(client, dense, cls.local_bm25(cache_dir, sparse_model_dir),
                   collection="claim_clause_children_bge_small_zh_v1", dense_model=SMALL_BGE)

    @staticmethod
    def keyword_text(text: str) -> str:
        return " ".join(re.findall(r"[\u3400-\u9fff]|[a-zA-Z0-9.]+", text))

    def __call__(self, context: ToolContext, chunks_ref: str, chunks: dict):
        from qdrant_client import models
        from qdrant_client.http.exceptions import ApiException

        variant = getattr(self.dense, "variant", "custom")
        scope = f"{context.scope.name}:{chunks_ref}:{variant}"
        children = chunks["children"]
        texts = [child["embedding_text"] for child in children]
        try:
            dense_vectors = self.dense.embed(texts)
            sparse_vectors = self.sparse.embed([self.keyword_text(text) for text in texts])
            points = [models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{scope}:{child['id']}")),
                vector={"dense": list(map(float, dense)), "bm25": models.SparseVector(
                    indices=list(map(int, sparse.indices)), values=list(map(float, sparse.values)),
                )},
                payload={"project_id": context.claim.project_id, "matter_id": context.claim.matter_id,
                         "revision_id": context.claim.revision_id, "snapshot_key": scope,
                         "chunks_ref": chunks_ref, "child_id": child["id"], "parent_id": child["parent_id"],
                         "document_id": child["document_id"], "number": child["number"], "path": child["path"],
                         "ordinal": child["ordinal"], "source": child["source"], "text": child["text"],
                         **{key: child[key] for key in ("level", "case_id") if key in child}},
            ) for child, dense, sparse in zip(children, dense_vectors, sparse_vectors, strict=True)]
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config={"dense": models.VectorParams(
                        size=len(points[0].vector["dense"]), distance=models.Distance.COSINE)},
                    sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                )
            self.client.upsert(self.collection, points=points, wait=True)
        except (ApiException, OSError, RuntimeError, ValueError) as error:
            raise ToolFailure("index_unavailable", "合同索引写入失败，快照未发布。") from error
        return {"key": scope, "collection": self.collection, "dense_model": self.dense_model,
                "dense_variant": variant, "dense_dimensions": len(points[0].vector["dense"]), "sparse_model": "Qdrant/bm25"}
