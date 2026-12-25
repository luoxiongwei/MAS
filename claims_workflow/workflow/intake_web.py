import os
import logging
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from starlette.background import BackgroundTask
from typing import Literal
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from claims_workflow.contracts import HumanAnswer, RunInput
from claims_workflow.paths import DATA_DIR, WEB_DIST
from claims_workflow.workflow.frontend_jobs import local_indexer, read_status, run_frontend, save_status
from claims_workflow.tools.frontend_backends import BGE_M3

WEB_DIR = WEB_DIST
MAX_FILE_MB = 50
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_FILES = 10
MAX_STATEMENT_LENGTH = 12000
FILE_SIGNATURES = {
    ".pdf": b"%PDF-",
    ".docx": b"PK\x03\x04",
    ".png": b"\x89PNG\r\n\x1a\n",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
}


class StoredDocument(BaseModel):
    id: str
    role: Literal["unclassified"] = "unclassified"
    filename: str
    size_bytes: int
    sha256: str


class IntakeReceipt(BaseModel):
    claimant_role: Literal["承包人"] = "承包人"
    documents: list[StoredDocument]
    run_input: RunInput


async def save_document(file: UploadFile, directory: Path) -> StoredDocument:
    name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(name).suffix.lower()
    signature = FILE_SIGNATURES.get(suffix)
    if signature is None or await file.read(len(signature)) != signature:
        raise HTTPException(422, "资料格式无法识别，请上传 PDF、DOCX、JPG 或 PNG 文件。")
    if file.size is not None and file.size > MAX_FILE_BYTES:
        raise HTTPException(413, f"单份文件不能超过 {MAX_FILE_MB} MB。")
    await file.seek(0)
    document_id = uuid4().hex
    digest = sha256()
    size = 0
    path = directory / f"{document_id}{suffix}"
    with path.open("wb") as output:
        while block := await file.read(1024 * 1024):
            size += len(block)
            if size > MAX_FILE_BYTES:
                raise HTTPException(413, f"单份文件不能超过 {MAX_FILE_MB} MB。")
            digest.update(block)
            output.write(block)
    if suffix == ".docx":
        try:
            with ZipFile(path) as archive:
                archive.getinfo("word/document.xml")
        except (BadZipFile, KeyError) as error:
            raise HTTPException(422, "请上传有效的 DOCX 文件。") from error
    return StoredDocument(id=document_id, filename=name, size_bytes=size, sha256=digest.hexdigest())


def create_app(data_dir: Path, *, api_key: str | None = None, indexer=None, run_job=run_frontend, run_chain=None) -> FastAPI:
    app = FastAPI(title="工程索赔受理")
    active = set()
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets", check_dir=False), name="assets")

    @app.get("/", include_in_schema=False)
    def form_page():
        if not (WEB_DIR / "index.html").is_file():
            return Response("请先在 webapp 目录执行 npm install 和 npm run build。", status_code=503, media_type="text/plain")
        return FileResponse(WEB_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/example-contract", include_in_schema=False)
    def example_contract():
        from docx import Document

        document = Document()
        document.add_heading("建设工程施工合同（演示）", level=1)
        for text in (
            "第一条 发包人负责办理工程开工所需审批手续。",
            "第二条 因审批手续欠缺暂停施工时，双方依第三条办理通知。",
            "第三条 停工和复工通知应以书面形式送达。",
            "第四条 已完工程量经签认后，按合同约定支付工程价款。",
            "第五条 发包人组织质量检查验收，承包人履行约定的保修义务。",
            "第六条 质量保证金按约定期限及条件返还。",
        ):
            document.add_paragraph(text)
        buffer = BytesIO()
        document.save(buffer)
        return Response(buffer.getvalue(), media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

    @app.post("/api/intakes", status_code=201, response_model=IntakeReceipt)
    async def submit(request: Request, background_tasks: BackgroundTasks):
        async with request.form(max_files=MAX_FILES, max_fields=2, max_part_size=64 * 1024) as payload:
            statement = payload.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                raise HTTPException(422, "请填写索赔事由。")
            if len(statement) > MAX_STATEMENT_LENGTH:
                raise HTTPException(422, "事由描述不能超过 12,000 字符。")
            role = payload.get("claimant_role", "承包人")
            if role not in ("承包人", "发包人", "未确认"):
                raise HTTPException(422, "己方合同身份无效。")
            uploads = [item for item in payload.getlist("documents") if isinstance(item, UploadFile)]
            if not uploads:
                raise HTTPException(422, "请上传至少一份相关文件。")

            matter_id = uuid4().hex
            data_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=data_dir) as staging:
                directory = Path(staging) / "submission"
                directory.mkdir()
                documents = [await save_document(file, directory) for file in uploads]
                receipt = IntakeReceipt(
                    documents=documents,
                    run_input=RunInput(
                        project_id=f"intake-{matter_id}",
                        matter_id=matter_id,
                        revision_id="1",
                        statement=statement,
                        claimant_role=role,
                        document_ids=tuple(doc.id for doc in documents),
                    ),
                )
                (directory / "receipt.json").write_text(receipt.model_dump_json(indent=2), encoding="utf-8")
                directory.rename(data_dir / matter_id)
            if api_key:
                save_status(data_dir / matter_id / "frontend.json", {"status": "queued", "actions": []})
                active.add(matter_id)

                def process():
                    try:
                        run_job(receipt.run_input, data_dir, api_key, indexer)
                    finally:
                        active.discard(matter_id)

                background_tasks.add_task(process)
            return receipt

    @app.get("/api/intakes/{matter_id}")
    def get_intake(matter_id: UUID):
        path = data_dir / matter_id.hex / "receipt.json"
        if not path.is_file():
            raise HTTPException(404, "未找到该受理单。")
        return FileResponse(path, media_type="application/json", headers={"Cache-Control": "no-store"})

    @app.get("/api/intakes/{matter_id}/frontend")
    def get_frontend(matter_id: UUID):
        folder = data_dir / matter_id.hex
        if not (folder / "receipt.json").is_file():
            raise HTTPException(404, "未找到该受理单。")
        status = read_status(folder / "frontend.json")
        if status["status"] in {"queued", "running"} and matter_id.hex not in active:
            status.update(status="failed", message="前台处理因服务停止而中断，受理材料已保存。")
        return JSONResponse(status, headers={"Cache-Control": "no-store"})

    def run_file(matter_id):
        folder = data_dir / matter_id.hex
        if not (folder / "receipt.json").is_file():
            raise HTTPException(404, "未找到该事项。")
        return folder / "workflow.json"

    @app.get("/api/intakes/{matter_id}/workflow")
    def workflow_status(matter_id: UUID):
        status = read_status(run_file(matter_id))
        if status["status"] == "running" and matter_id.hex not in active:
            status.update(status="failed", message="运行中断，可恢复检查点。")
        return JSONResponse({k: v for k, v in status.items() if k not in {"document", "artifact", "report"}},
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/intakes/{matter_id}/workflow", status_code=202)
    async def advance(matter_id: UUID, background_tasks: BackgroundTasks, reply: HumanAnswer | None = None,
                      restart: bool = False):
        path = run_file(matter_id)
        previous = read_status(path)
        front = read_status(path.parent / "frontend.json")
        if not api_key or front["status"] not in ("completed", "partial"):
            raise HTTPException(409, "前台尚未交付或未配置模型。")
        if matter_id.hex in active:
            raise HTTPException(409, "正在执行，请勿重复提交。")
        if reply:
            if (restart or not reply.text.strip() or previous["status"] != "awaiting_answer" or
                    any(previous.get(k) != getattr(reply, k) for k in ("revision_id", "question_id", "issue_id"))):
                raise HTTPException(409, "补充内容为空或问题版本已变更。")
        elif not restart and previous["status"] not in ("saved", "failed", "running"):
            raise HTTPException(409, "请先答复当前问题或新建独立运行。")
        run_id = uuid4().hex if restart else previous.get("run_id") or uuid4().hex
        save_status(path, {"status": "running", "run_id": run_id})
        active.add(matter_id.hex)

        def execute():
            try:
                from claims_workflow.workflow.analysis_run import run_web
                result = (run_chain or run_web)(data_dir, matter_id, run_id, api_key, reply)
                save_status(path, {**result, "run_id": run_id})
            except Exception:
                logging.getLogger(__name__).exception("Workflow failed for %s", matter_id)
                save_status(path, {"status": "failed", "run_id": run_id,
                                   "message": "运行中断，请恢复检查点或新建独立运行。"})
            finally:
                active.discard(matter_id.hex)

        background_tasks.add_task(execute)
        return {"status": "running", "run_id": run_id}

    @app.get("/api/intakes/{matter_id}/draft")
    def download(matter_id: UUID, bundle: bool = False):
        path = run_file(matter_id)
        status = read_status(path)
        document = Path(status.get("document") or ".").resolve()
        if (not status["status"].startswith("draft_") or not document.is_file()
                or document.suffix.lower() != ".md"
                or not document.is_relative_to((path.parent / "artifacts").resolve())):
            raise HTTPException(404, "暂无可下载工作稿。")
        if bundle:
            with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as stream:
                archive = Path(stream.name)
            try:
                with ZipFile(archive, "w") as package:
                    package.write(document, document.name)
                    for item in sorted((document.parent / "案例附件").glob("附件*-*")):
                        if (item.is_file() and item.suffix.lower() in (".pdf", ".md")
                                and item.resolve().is_relative_to(document.parent)):
                            package.write(item, item.relative_to(document.parent).as_posix())
                return FileResponse(archive, filename="工程索赔工作稿与案例附件.zip",
                                    background=BackgroundTask(archive.unlink), headers={"Cache-Control": "no-store"})
            except Exception:
                archive.unlink(missing_ok=True)
                raise
        return FileResponse(document, filename=document.name, media_type="text/markdown",
                            headers={"Cache-Control": "no-store"})

    return app


data_dir = DATA_DIR
bundled_model_dir = data_dir / "models" / "bge-m3-int8"
index_path = os.environ.get("CLAIMS_QDRANT_PATH")
embedding_cache = os.environ.get("CLAIMS_EMBEDDING_CACHE")
embedding_model_dir = os.environ.get("CLAIMS_BGE_M3_PATH")
model_dir = Path(embedding_model_dir) if embedding_model_dir else None
if model_dir is None and (bundled_model_dir / "model_int8.onnx").is_file():
    model_dir = bundled_model_dir
app = create_app(data_dir, api_key=os.environ.get("DEEPSEEK_API_KEY"),
                 run_job=partial(run_frontend, low_memory=True), indexer=local_indexer(
    Path(index_path) if index_path else data_dir / "qdrant" if model_dir is not None else None,
    Path(embedding_cache) if embedding_cache else None,
    model_dir,
    dense_model=BGE_M3,
))
