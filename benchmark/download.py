"""Download and checksum the exact CORD-v2 shards and CPU OCR models for this run."""

import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(
    os.environ.get(
        "CORD_BENCH_DIR", Path(__file__).resolve().parents[1] / ".benchmark-work"
    )
)
DATA_URL = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data/"
RAPID_URL = "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/"
REC_URL = "https://huggingface.co/cycloneboy/en_PP-OCRv4_rec_infer/resolve/fe2ad9563440e9001410fc65241cc500ef4265f6/model.onnx"
SHARDS = {
    "train-00000-of-00004-b4aaeceff1d90ecb.parquet": "da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc",
    "train-00001-of-00004-7dbbe248962764c5.parquet": "cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e",
    "train-00002-of-00004-688fe1305a55e5cc.parquet": "591e2db8fe8b1d364b054f46e8c375b7f00e72578914ba46a573b6858162cab2",
    "train-00003-of-00004-2d0cd200555ed7fd.parquet": "1ffd9de8d6fbcee7630fd4cdfedff05b9b7fabc0fae4fc17557c5fe7cf178748",
    "test-00000-of-00001-9c204eb3f4e11791.parquet": "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7",
}
MODELS = {
    "det.onnx": (
        RAPID_URL + "PP-OCRv4/en_PP-OCRv3_det_infer.onnx",
        "f139598bc2af4e4b6fe98dec11574e30edfdd91fc94ac1425c18ace3bd5a866b",
    ),
    "rec.onnx": (
        REC_URL,
        "02672d591fee561a95a2491bd5504d66c812b145d1043026c5658ecc165c7e85",
    ),
    "cls.onnx": (
        RAPID_URL + "PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    ),
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def fetch(path, url, expected):
    if path.exists():
        verify(path, expected)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as src, temp_path.open("wb") as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
            verify(temp_path, expected)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Verified {path.name}", flush=True)


if __name__ == "__main__":
    for name, checksum in SHARDS.items():
        fetch(ROOT / "cord-data" / name, DATA_URL + name, checksum)
    for name, (url, checksum) in MODELS.items():
        fetch(ROOT / "ocr-models" / name, url, checksum)
