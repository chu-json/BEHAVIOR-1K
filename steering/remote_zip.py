"""List / extract members of a large zip over HTTP range requests, without downloading the whole archive.

    python3 steering/remote_zip.py list URL [--grep PATTERN]
    python3 steering/remote_zip.py get URL MEMBER [MEMBER ...] --out DIR      (or --prefix PREFIX to get a folder)

Used for the 135 GB CyberWAM archive (Google Drive supports byte ranges): only the needed checkpoint files land on disk.
"""

import argparse
import io
import os
import shutil
import sys
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "steering-remote-zip"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _fetch(self, start, end):  # inclusive
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "steering-remote-zip"})
        with urllib.request.urlopen(req) as r:
            return r.read()

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:  # large sequential reads (member payloads): fetch directly
            data = self._fetch(self.pos, self.pos + n - 1)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                b = p // self.block
                if b not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    self.cache[b] = self._fetch(b * self.block, min(self.size, (b + 1) * self.block) - 1)
                chunk = self.cache[b][p - b * self.block :]
                take = chunk[: n - len(out)]
                out += take
                p += len(take)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "get"])
    ap.add_argument("url")
    ap.add_argument("members", nargs="*")
    ap.add_argument("--grep", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    z = zipfile.ZipFile(HTTPRangeFile(a.url))
    infos = z.infolist()
    if a.cmd == "list":
        tot = 0
        for i in infos:
            if a.grep and a.grep not in i.filename:
                continue
            tot += i.file_size
            print(f"{i.file_size / 1e9:9.3f} GB  {'stored' if i.compress_type == 0 else 'deflate'}  {i.filename}")
        print(f"{len(infos)} entries; listed {tot / 1e9:.1f} GB", file=sys.stderr)
        return
    want = [i for i in infos if i.filename in a.members or (a.prefix and i.filename.startswith(a.prefix))]
    for i in want:
        dst = os.path.join(a.out, i.filename)
        if i.is_dir():
            os.makedirs(dst, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) == i.file_size:
            print("skip (done)", i.filename)
            continue
        with z.open(i) as src, open(dst + ".part", "wb") as f:
            shutil.copyfileobj(src, f, 64 << 20)
        os.replace(dst + ".part", dst)
        print(f"got {i.filename} ({i.file_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
