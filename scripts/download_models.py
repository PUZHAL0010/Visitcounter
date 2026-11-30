"""Download the model weights into models/ and check their sha256.

    python scripts/download_models.py

Sources (pinned):
- yolov8n-face.onnx: YOLOv8n-face (derronqi/yolov8-face, GPL-3.0), the ONNX export from
  hpc203/yolov8-face-landmarks-opencv-dnn, the implementation the upstream README links to.
  The input height/width are marked dynamic after download so `det_input_size` can be changed;
  the weights themselves are not touched.
- w600k_mbf.onnx: ArcFace MobileFaceNet from InsightFace's buffalo_s pack (official release).
"""
import hashlib
import http.client
import io
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

DETECTOR = {
    "file": "yolov8n-face.onnx",
    "url": "https://raw.githubusercontent.com/hpc203/yolov8-face-landmarks-opencv-dnn/"
    "3deb14bb4454527fe81e94383c771078efc7c465/weights/yolov8n-face.onnx",
    "mirrors": [
        "https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn/"
        "raw/3deb14bb4454527fe81e94383c771078efc7c465/weights/yolov8n-face.onnx",
        "https://cdn.jsdelivr.net/gh/hpc203/yolov8-face-landmarks-opencv-dnn@"
        "3deb14bb4454527fe81e94383c771078efc7c465/weights/yolov8n-face.onnx",
    ],
    "sha256": "d22820ff253677420e56562f8351955f741bfed7ab4960cf74aed543f52afeb5",
}
RECOGNIZER = {
    "file": "w600k_mbf.onnx",
    "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
    "sha256": "d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e",
    "member": "w600k_mbf.onnx",
    "member_sha256": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
}


def _fetch_curl(url, tmp_path):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return None
    print(f"  trying system curl (native TLS): {url}")
    res = subprocess.run(
        [curl, "--fail", "--location", "--retry", "3", "--connect-timeout", "30", "-o", str(tmp_path), url],
        check=False,
    )
    if res.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
        return tmp_path.read_bytes()
    return None


def fetch(url, sha256, part_path=None, retries=3, mirrors=()):
    """Download URL with strict SSL verification, TLS 1.2/curl/mirror fallback, Range resume, and SHA256 check."""
    tmp = Path(part_path) if part_path else None
    urls = [url, *mirrors]
    data = None

    for candidate in urls:
        downloaded = tmp.stat().st_size if (tmp and tmp.exists()) else 0
        for attempt in range(1, retries + 1):
            ctx = ssl.create_default_context()
            if attempt >= 2:
                # Some CDNs/proxies drop TLS 1.3 ClientHello; fall back to TLS 1.2 with full cert verification.
                ctx.maximum_version = ssl.TLSVersion.TLSv1_2
            headers = {"User-Agent": "KatoVision-ModelDownloader/1.0"}
            if tmp and downloaded > 0:
                headers["Range"] = f"bytes={downloaded}-"
            req = urllib.request.Request(candidate, headers=headers)
            try:
                print(f"downloading {candidate} (attempt {attempt}/{retries}, offset={downloaded})")
                with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
                    status = getattr(r, "status", 200)
                    mode = "ab" if (tmp and status == 206) else "wb"
                    if mode == "wb":
                        downloaded = 0
                    if tmp:
                        with open(tmp, mode) as f:
                            while True:
                                chunk = r.read(256 * 1024)
                                if not chunk:
                                    break
                                f.write(chunk)
                                downloaded += len(chunk)
                        data = tmp.read_bytes()
                    else:
                        chunks = []
                        while True:
                            chunk = r.read(256 * 1024)
                            if not chunk:
                                break
                            chunks.append(chunk)
                        data = b"".join(chunks)
                break
            except urllib.error.HTTPError as err:
                if err.code == 416 and tmp and tmp.exists():
                    if hashlib.sha256(tmp.read_bytes()).hexdigest() == sha256:
                        data = tmp.read_bytes()
                        break
                    tmp.unlink()
                    downloaded = 0
                print(f"  warning: HTTP error ({err})")
            except (ssl.SSLError, urllib.error.URLError, http.client.IncompleteRead, TimeoutError, OSError) as err:
                print(f"  warning: download interrupted ({err})")
                if tmp and tmp.exists():
                    downloaded = tmp.stat().st_size
            time.sleep(min(2 ** attempt, 6))

        if data is None and tmp:
            data = _fetch_curl(candidate, tmp)
        if data is not None:
            got = hashlib.sha256(data).hexdigest()
            if got == sha256:
                if tmp and tmp.exists():
                    tmp.unlink()
                return data
            print(f"  warning: sha256 mismatch from {candidate} (got {got})")
            data = None
            if tmp and tmp.exists():
                tmp.unlink()

    sys.exit(f"failed to download {url} (and {len(mirrors)} mirrors) with valid sha256 {sha256}")


def make_input_dynamic(model_bytes):
    try:
        import onnx
    except ImportError as err:
        sys.exit(f"missing 'onnx' package required to mark dynamic input dimensions ({err}). Install with: pip install onnx")
    m = onnx.load_from_string(model_bytes)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    for out in m.graph.output:
        od = out.type.tensor_type.shape.dim
        od[2].dim_param, od[3].dim_param = f"{out.name}_h", f"{out.name}_w"
    del m.graph.value_info[:]
    return m.SerializeToString()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    MODELS_DIR.mkdir(exist_ok=True)

    det_path = MODELS_DIR / DETECTOR["file"]
    det_orig_path = MODELS_DIR / "yolov8n-face.original.onnx"
    det_sha_path = MODELS_DIR / f"{DETECTOR['file']}.sha256"

    det_ok = (
        det_path.exists()
        and det_orig_path.exists()
        and sha256_bytes(det_orig_path.read_bytes()) == DETECTOR["sha256"]
        and det_sha_path.exists()
        and sha256_bytes(det_path.read_bytes()) == det_sha_path.read_text(encoding="utf-8").strip()
    )
    if not det_ok:
        raw = fetch(
            DETECTOR["url"],
            DETECTOR["sha256"],
            part_path=det_path.with_suffix(".onnx.part"),
            mirrors=DETECTOR.get("mirrors", ()),
        )
        tmp_orig = det_orig_path.with_suffix(".onnx.tmp")
        tmp_orig.write_bytes(raw)
        os.replace(tmp_orig, det_orig_path)

        derived = make_input_dynamic(raw)
        tmp_det = det_path.with_suffix(".onnx.tmp")
        tmp_det.write_bytes(derived)
        os.replace(tmp_det, det_path)
        det_sha_path.write_text(sha256_bytes(derived) + "\n", encoding="utf-8")

    rec_path = MODELS_DIR / RECOGNIZER["file"]
    rec_ok = rec_path.exists() and sha256_bytes(rec_path.read_bytes()) == RECOGNIZER["member_sha256"]
    if not rec_ok:
        zip_part = MODELS_DIR / "buffalo_s.zip.part"
        with zipfile.ZipFile(io.BytesIO(fetch(RECOGNIZER["url"], RECOGNIZER["sha256"], part_path=zip_part))) as z:
            data = z.read(RECOGNIZER["member"])
        if sha256_bytes(data) != RECOGNIZER["member_sha256"]:
            sys.exit(f"sha256 mismatch for {RECOGNIZER['member']}")
        tmp_rec = rec_path.with_suffix(".onnx.tmp")
        tmp_rec.write_bytes(data)
        os.replace(tmp_rec, rec_path)

    print(f"models ready in {MODELS_DIR}")


if __name__ == "__main__":
    main()
