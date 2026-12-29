import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

EVALUATION = Path(__file__).resolve().parent
ROOT = EVALUATION.parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def external(path):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Choose storage outside the repository")
    return path


def drive_request(folder, name):
    token = os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN")
    if not folder or not token:
        raise FileNotFoundError(
            f"Missing data/again/{name}. Supply cached CSVs or --again-folder ID "
            "and GOOGLE_DRIVE_ACCESS_TOKEN"
        )
    base = "https://www.googleapis.com/drive/v3/files"

    def authorized(url):
        request = Request(url)
        request.add_unredirected_header("Authorization", "Bearer " + token)
        return request

    for part in Path(name).parts:
        if not folder.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Expected a Google Drive folder ID")
        query = urlencode(
            {
                "q": f"'{folder}' in parents and name = '{part}' and trashed = false",
                "fields": "nextPageToken,files(id)",
            }
        )
        with urlopen(authorized(base + "?" + query), timeout=30) as response:
            entries = json.load(response)
        if entries.get("nextPageToken") or len(entries["files"]) != 1:
            raise ValueError(f"Missing or ambiguous Drive entry: {part}")
        folder = entries["files"][0]["id"]
    return authorized(f"{base}/{folder}?alt=media")


def download(request, path, item):
    part = external(path.with_suffix(path.suffix + ".part"))
    offset = part.stat().st_size if part.exists() else 0
    if offset < item["bytes"]:
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        with urlopen(request, timeout=90) as response:
            if response.status == 200:
                offset = 0
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected download range")
            with part.open("ab" if offset else "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    if f.tell() > item["bytes"]:
                        break
    size = part.stat().st_size
    if size < item["bytes"]:
        raise OSError(f"Incomplete download of {path.name}. Rerun to resume")
    if size != item["bytes"] or digest(part) != item["sha256"]:
        part.unlink()
        raise ValueError(f"Source differs from manifest: {path.name}")
    part.replace(path)


def acquire(root, study, source, again_folder=None):
    folder = root / "data" / ("again" if study == "again" else "")
    for item in source["files"]:
        path = external(folder / item["name"])
        if not path.exists():
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            request = (
                drive_request(again_folder, item["name"])
                if study == "again"
                else Request(item["url"])
            )
            download(request, path, item)
        else:
            info = path.stat()
            if info.st_size != item["bytes"] or digest(path) != item["sha256"]:
                raise ValueError(f"Cache differs from manifest: {path}")
    return folder


def dataset_hashes(manifest, selected):
    return {item["name"]: item["sha256"] for study in selected for item in manifest[study]["files"]}
