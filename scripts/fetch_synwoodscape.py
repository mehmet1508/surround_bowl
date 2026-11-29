"""
fetch_synwoodscape.py
=====================

Download only the files this project needs from the 40 GB SynWoodScape zip,
without downloading the archive.

A ZIP archive keeps its table of contents (the "central directory") at the
end of the file, and every member can be located and decompressed on its own.
Google Drive serves the archive with HTTP range support, so this script wraps
the remote file in a seekable file object that fetches byte ranges on demand
and hands it to Python's ``zipfile``. Only the central directory (a few MB)
and the selected members are transferred.

Fetched per sample (camera ids FV, RV, MVL, MVR and the BEV reference camera):
    rgb_images/<id>_<cam>.png                  fisheye / BEV images
    semantic_annotations/gtLabels/<id>_<cam>.png  class ids (24 = ego vehicle)
plus calibration_data/*.json and the README.

Usage:
    python scripts/fetch_synwoodscape.py --list
    python scripts/fetch_synwoodscape.py --samples 20 --out data/synwoodscape_raw
"""

import argparse
import io
import re
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

# Public Google Drive id of SynWoodScape_V0.1.1.zip (WoodScape "Extensions").
DRIVE_FILE_ID = "1CDuzEbjK1hPbMItoJwrLIMgK25FSRM6_"
DRIVE_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_FILE_ID}&export=download&confirm=t"

CAMERAS = ("FV", "RV", "MVL", "MVR", "BEV")
# Archive sub-folders to fetch per sample, relative to the dataset root.
PER_SAMPLE_DIRS = ("rgb_images", "semantic_annotations/gtLabels")


class HttpRangeFile(io.RawIOBase):
    """
    Read-only, seekable file object backed by HTTP range requests.

    Reads are served from aligned blocks that are cached, because ``zipfile``
    issues many tiny reads (headers) close to each other.
    """

    def __init__(self, url: str, block_size: int = 1 << 20, max_cached_blocks: int = 64):
        """
        Inputs:  url               - URL that answers Range requests with 206.
                 block_size        - bytes fetched per request.
                 max_cached_blocks - size of the block cache.
        Outputs: none.
        """
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.max_cached_blocks = max_cached_blocks
        self._cache = {}
        self._pos = 0
        self.bytes_downloaded = 0
        self.size = self._query_size()

    def _request(self, start: int, end: int) -> bytes:
        """
        Fetch bytes [start, end] (inclusive) with retries.

        Inputs:  start, end - byte offsets.
        Outputs: the bytes received.
        """
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                # urllib.request.urlopen(request) -> HTTP response object.
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise IOError(f"server ignored the range request (HTTP {response.status})")
                    data = response.read()
                self.bytes_downloaded += len(data)
                return data
            except (OSError, IOError) as error:
                if attempt == 4:
                    raise
                print(f"  retry {attempt + 1} after error: {error}")
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def _query_size(self) -> int:
        """
        Total file size from the Content-Range header of a 1-byte request.

        Inputs:  none.
        Outputs: size in bytes.
        """
        request = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            match = re.search(r"/(\d+)$", response.headers.get("Content-Range", ""))
        if not match:
            raise IOError("server does not report Content-Range; partial download impossible")
        return int(match.group(1))

    def _block(self, index: int) -> bytes:
        """
        Return one cached block, downloading it if needed.

        Inputs:  index - block number.
        Outputs: block bytes (shorter at the end of the file).
        """
        if index not in self._cache:
            if len(self._cache) >= self.max_cached_blocks:
                self._cache.pop(next(iter(self._cache)))  # drop the oldest block
            start = index * self.block_size
            end = min(start + self.block_size, self.size) - 1
            self._cache[index] = self._request(start, end)
        return self._cache[index]

    # io.RawIOBase interface -------------------------------------------------
    def readable(self) -> bool:
        """Inputs: none. Outputs: True."""
        return True

    def seekable(self) -> bool:
        """Inputs: none. Outputs: True."""
        return True

    def tell(self) -> int:
        """Inputs: none. Outputs: current position."""
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """
        Inputs:  offset, whence - as for io.IOBase.seek.
        Outputs: new absolute position.
        """
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer) -> int:
        """
        Fill ``buffer`` from the current position.

        Large reads (member data) bypass the cache and are fetched in one
        request; small reads go through the block cache.

        Inputs:  buffer - writable bytes-like object.
        Outputs: number of bytes read (0 at end of file).
        """
        wanted = min(len(buffer), self.size - self._pos)
        if wanted <= 0:
            return 0
        if wanted > 4 * self.block_size:
            data = self._request(self._pos, self._pos + wanted - 1)
        else:
            chunks, pos, remaining = [], self._pos, wanted
            while remaining > 0:
                block = self._block(pos // self.block_size)
                offset = pos % self.block_size
                piece = block[offset: offset + remaining]
                chunks.append(piece)
                pos += len(piece)
                remaining -= len(piece)
            data = b"".join(chunks)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


def dataset_parts(member: str) -> tuple:
    """
    Path components of a member relative to the dataset root.

    The archive nests the data as SynWoodScape_V0.1.1/SynWoodScape_V0.1.0/...,
    so everything up to the last folder named SynWoodScape* is dropped.

    Inputs:  member - archive member name.
    Outputs: tuple of path components (empty for the root folders).
    """
    parts = PurePosixPath(member).parts
    roots = [i for i, part in enumerate(parts) if part.startswith("SynWoodScape")]
    return parts[roots[-1] + 1:] if roots else parts


def summarise(names_sizes: list) -> None:
    """
    Print file counts and uncompressed sizes per top-level folder.

    Inputs:  names_sizes - list of (member name, uncompressed size).
    Outputs: none (prints).
    """
    totals = defaultdict(lambda: [0, 0])
    for name, size in names_sizes:
        parts = dataset_parts(name)
        key = "/".join(parts[:2]) if len(parts) > 2 else "/".join(parts[:1])
        totals[key][0] += 1
        totals[key][1] += size
    for key, (count, size) in sorted(totals.items(), key=lambda kv: -kv[1][1]):
        print(f"{size / 1e9:8.2f} GB  {count:6d} files  {key}")


def select_members(names: list, num_samples: int) -> list:
    """
    Choose the archive members to extract.

    Samples are spread evenly over the available ids so that different
    weather / lighting conditions are covered.

    Inputs:  names       - all member names in the archive.
             num_samples - number of samples to fetch.
    Outputs: sorted list of member names.
    """
    rgb = re.compile(r"rgb_images/(\d+)_FV\.png$")
    ids = sorted({m.group(1) for n in names if "previous" not in n and (m := rgb.search(n))})
    step = max(1, len(ids) // max(num_samples, 1))
    chosen = set(ids[::step][:num_samples])

    wanted = []
    for name in names:
        parts = dataset_parts(name)
        if name.endswith("/") or not parts:
            continue
        if parts[0] == "calibration_data" or parts[-1].lower() == "readme.txt":
            wanted.append(name)
            continue
        parent = "/".join(parts[:-1])
        match = re.fullmatch(r"(\d+)_(" + "|".join(CAMERAS) + r")\.png", parts[-1])
        if parent in PER_SAMPLE_DIRS and match and match.group(1) in chosen:
            wanted.append(name)
    return sorted(wanted)


def safe_destination(out_dir: Path, member: str) -> Path:
    """
    Map an archive member to a path under ``out_dir`` (drops the archive's
    root folders, rejects path traversal).

    Inputs:  out_dir - extraction root; member - archive member name.
    Outputs: destination path.
    """
    parts = dataset_parts(member)
    if not parts or any(p in ("..", "") or p.startswith("/") for p in parts):
        raise ValueError(f"unsafe member path: {member}")
    return out_dir.joinpath(*parts)


def main():
    """
    List the archive or fetch a subset of it.

    Inputs:  none (command-line arguments).
    Outputs: none.
    """
    parser = argparse.ArgumentParser(description="Partial download of SynWoodScape from Google Drive.")
    parser.add_argument("--list", action="store_true", help="only print the archive structure")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/synwoodscape_raw"))
    args = parser.parse_args()

    remote = HttpRangeFile(DRIVE_URL)
    print(f"Archive size: {remote.size / 1e9:.2f} GB")
    # zipfile.ZipFile(fileobj) reads the central directory via seek/read.
    archive = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 16))
    infos = archive.infolist()
    print(f"Central directory: {len(infos)} entries ({remote.bytes_downloaded / 1e6:.1f} MB downloaded)")

    if args.list:
        summarise([(i.filename, i.file_size) for i in infos])
        return

    members = select_members([i.filename for i in infos], args.samples)
    total = sum(archive.getinfo(m).compress_size for m in members)
    print(f"Fetching {len(members)} files, {total / 1e6:.1f} MB compressed")
    for index, member in enumerate(members, 1):
        destination = safe_destination(args.out, member)
        if destination.exists() and destination.stat().st_size == archive.getinfo(member).file_size:
            continue  # resume support
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, open(destination, "wb") as target:
            target.write(source.read())
        if index % 20 == 0 or index == len(members):
            print(f"  {index}/{len(members)}  ({remote.bytes_downloaded / 1e6:.1f} MB downloaded)")
    print(f"Done: {args.out.resolve()}")


if __name__ == "__main__":
    main()
