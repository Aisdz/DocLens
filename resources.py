"""Fetch only public, versioned data. No authentication or uploads."""
from pathlib import Path
import hashlib
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CACHE = Path(".cache")
MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIR = CACHE / REVISION
SQUAD = CACHE / "squad.parquet"
SQUAD_LINK = ("https://huggingface.co/datasets/rajpurkar/squad/resolve/"
              "0a3a8b7b57e8578ec40b2d2bb4c75aca1a6d6ce1/plain_text/train-00000-of-00001.parquet")
SQUAD_SHA = "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b"
WEIGHTS_SHA = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


def get_resource(url, path, checksum=None):
    def validate(p):
        if checksum:
            with p.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Unexpected checksum for {path.name}")
        elif path.suffix == ".json":
            json.loads(p.read_text(encoding="utf8"))
        elif p.stat().st_size < 1000:
            raise ValueError(f"Incomplete download of {path.name}")

    if path.is_file():
        validate(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", path.name, flush=True)
    part = path.with_suffix(path.suffix + ".part")
    with requests.Session() as session:
        retries = Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        with session.get(url, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with part.open("wb") as out:
                for block in response.iter_content(1024 * 512):
                    out.write(block)
    validate(part)
    part.replace(path)


def prepare():
    get_resource(SQUAD_LINK, SQUAD, SQUAD_SHA)
    base = f"https://huggingface.co/{MINILM_ID}/resolve/{REVISION}/"
    for name in ("config.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"):
        get_resource(base + name, MODEL_DIR / name,
                     {"model.safetensors": WEIGHTS_SHA,
                      "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}.get(name))


BOOKS = {
    "deep_learning": ("https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf",
                      "05622e4e874eb4027f6ea690269c8e0d64f72db75067b7978eb09676e183b9df"),
    "psychology": ("https://opentextbc.ca/introductiontopsychology/open/download?type=pdf",
                   "dcc0abeef557329ebc29645bf2b8169bb8051d1e46100a690e4f414928ef1a55"),
    "python": ("https://greenteapress.com/thinkpython2/thinkpython2.pdf",
               "6033000bac3f9268ad75ee041bf8e5d9a3bc8a33bb156399cbd014918cb59f94"),
}


def book_paths():
    """Use local copies first. Only fetch missing files, never overwrite a book."""
    paths = []
    for name, (url, checksum) in BOOKS.items():
        targets = [folder / f"{name}.pdf" for folder in [Path("books"), Path("../books")]]
        path = next((p for p in targets if p.is_file()), targets[0])
        if not path.exists():
            try:
                get_resource(url, path, checksum)
            except (requests.RequestException, ValueError) as exc:
                raise RuntimeError(f"Cannot fetch the reference edition of {name}. "
                                   "See README for the exact edition and file name.") from exc
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                print(f"Different file for {name}. Verify the edition and page labels.")
        paths.append(path)
    return paths


if __name__ == "__main__":
    prepare()
    print("SQuAD and MiniLM are ready.")
