import hashlib
import re
import ssl
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import certifi

# Where the build puts the weights; ships with the deploy
WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
MAX_WEIGHTS_BYTES = 256 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60
CHUNK_BYTES = 1024 * 1024
VERSION_LENGTH = 12
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
FILE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WeightsError(RuntimeError):
    """A weights file is missing, too big, or doesn't match its pinned hash"""


@dataclass(frozen=True)
class Weights:
    """A weights file a model needs: its name in the weights folder, where to download it, and its pinned SHA-256"""

    file: str
    url: str
    sha256: str

    def __post_init__(self) -> None:
        """Refuses a file name that could leave the weights folder, a URL that isn't https, or a malformed hash"""
        if not FILE_PATTERN.match(self.file):
            raise ValueError(f"Weights file {self.file!r} must be a plain file name.")

        if not self.url.startswith("https://"):
            raise ValueError(f"Weights for {self.file} must download over https.")

        if not SHA256_PATTERN.match(self.sha256):
            raise ValueError(f"Weights for {self.file} need a SHA-256 of 64 lowercase hex digits.")


def sha256_of(path: Path) -> str:
    """Hashes a file in chunks, so a large one never sits in memory whole"""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)

    return digest.hexdigest()


def check(weights: Weights, folder: Path = WEIGHTS_DIR) -> Path:
    """Returns the path of a weights file once it's there with its pinned SHA-256"""
    path = folder / weights.file

    if not path.is_file():
        raise WeightsError(f"{path} is missing: run `python -m drew.drawer` to download it.")

    if sha256_of(path) != weights.sha256:
        raise WeightsError(f"{path} doesn't match its pinned SHA-256: download it again.")

    return path


def fetch(weights: Weights, folder: Path = WEIGHTS_DIR) -> Path:
    """Downloads a weights file unless a good copy is there; a download that doesn't match its hash is never kept"""
    path = folder / weights.file

    if path.is_file() and sha256_of(path) == weights.sha256:
        return path

    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.part")
    digest = hashlib.sha256()
    size = 0
    context = ssl.create_default_context(cafile=certifi.where())

    try:
        with (
            urlopen(weights.url, timeout=DOWNLOAD_TIMEOUT_SECONDS, context=context) as response,
            partial.open("wb") as out,
        ):
            while chunk := response.read(CHUNK_BYTES):
                size += len(chunk)

                if size > MAX_WEIGHTS_BYTES:
                    raise WeightsError(f"{weights.url} is over {MAX_WEIGHTS_BYTES} bytes.")

                digest.update(chunk)
                out.write(chunk)

        if digest.hexdigest() != weights.sha256:
            raise WeightsError(f"{weights.url} doesn't match the SHA-256 pinned for {weights.file}.")

        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)

    return path


def version_of(weights: Sequence[Weights]) -> str:
    """Names a set of weights by the start of the hash of their hashes, or nothing for a model without weights"""
    if not weights:
        return ""

    return hashlib.sha256("".join(item.sha256 for item in weights).encode()).hexdigest()[:VERSION_LENGTH]
