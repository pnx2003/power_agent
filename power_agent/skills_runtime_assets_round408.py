"""Serve immutable SkillsBench assets with byte-range download resumption."""
from pathlib import Path
import re


def serve_asset(handler,path):
    path=Path(path)
    if handler.command not in ('GET','HEAD') or not path.is_file():
        handler.send_error(404);return
    size=path.stat().st_size;start=0;end=size-1
    requested=handler.headers.get('Range')
    if requested:
        match=re.fullmatch(r'bytes=(\d+)-(\d*)',requested)
        if not match:
            handler.send_error(416);return
        start=int(match[1]);end=min(int(match[2]),size-1) if match[2] else size-1
        if start>=size or end<start:
            handler.send_response(416);handler.send_header('Content-Range',f'bytes */{size}');handler.end_headers();return
    handler.send_response(206 if requested else 200)
    handler.send_header('Accept-Ranges','bytes')
    handler.send_header('Content-Length',str(end-start+1))
    handler.send_header('Content-Type','application/octet-stream')
    if requested:handler.send_header('Content-Range',f'bytes {start}-{end}/{size}')
    handler.end_headers()
    if handler.command=='GET':
        try:
            with path.open('rb') as source:
                source.seek(start);remaining=end-start+1
                while remaining:
                    chunk=source.read(min(131072,remaining))
                    if not chunk:break
                    handler.wfile.write(chunk);remaining-=len(chunk)
        except (BrokenPipeError,ConnectionResetError):handler.close_connection=True
