"""Serve a local results directory with MP4 byte-range seeking."""

import argparse
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class VideoHandler(SimpleHTTPRequestHandler):
    """Serve local gallery assets and byte ranges for video playback."""

    def send_head(self):
        self.range_remaining = None
        path = Path(self.translate_path(self.path))
        header = self.headers.get("Range")
        if not header or not path.is_file():
            return super().send_head()
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
        size = path.stat().st_size
        if not match or not any(match.groups()) or size == 0:
            self.send_error(416, "Invalid byte range")
            return None
        left, right = match.groups()
        start = int(left) if left else max(0, size - int(right))
        stop = min(int(right), size - 1) if left and right else size - 1
        if start > stop or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        stream = path.open("rb")
        stream.seek(start)
        self.range_remaining = stop - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
        self.send_header("Content-Length", str(self.range_remaining))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        return stream

    def copyfile(self, source, target):
        try:
            if self.range_remaining is None:
                return super().copyfile(source, target)
            while self.range_remaining:
                chunk = source.read(min(1024 * 1024, self.range_remaining))
                if not chunk:
                    break
                target.write(chunk)
                self.range_remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A browser seeking elsewhere cancels the preceding request.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(VideoHandler, directory=str(args.directory.resolve()))
    )
    print(f"Gallery: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
