"""Exact and perceptual image hashing utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest without loading the file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        while chunk := image_file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(image: Image.Image, hash_size: int = 8) -> int:
    """Return a 64-bit dHash that is robust to small encoding differences."""
    grayscale = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    # Pillow added this replacement for getdata() before its type stubs caught up.
    pixels: list[int] = list(grayscale.get_flattened_data())  # type: ignore[attr-defined]
    result = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for column in range(hash_size):
            result <<= 1
            result |= pixels[offset + column] > pixels[offset + column + 1]
    return result


def hamming_distance(left: int, right: int) -> int:
    """Count differing bits between two integer hashes."""
    return (left ^ right).bit_count()


class BKTree:
    """A compact metric tree for scalable near-duplicate hash lookup."""

    def __init__(self) -> None:
        self._root: tuple[int, dict[int, object]] | None = None

    def add(self, value: int) -> None:
        """Insert a hash into the tree."""
        if self._root is None:
            self._root = (value, {})
            return
        node = self._root
        while True:
            node_value, children = node
            distance = hamming_distance(value, node_value)
            child = children.get(distance)
            if child is None:
                children[distance] = (value, {})
                return
            node = child  # type: ignore[assignment]

    def query(self, value: int, radius: int) -> list[int]:
        """Return stored hashes within the requested Hamming radius."""
        if self._root is None:
            return []
        matches: list[int] = []
        pending = [self._root]
        while pending:
            node_value, children = pending.pop()
            distance = hamming_distance(value, node_value)
            if distance <= radius:
                matches.append(node_value)
            lower, upper = distance - radius, distance + radius
            pending.extend(
                child  # type: ignore[misc]
                for edge, child in children.items()
                if lower <= edge <= upper
            )
        return matches
