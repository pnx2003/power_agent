"""Fetch official SaaS-Bench archives once into shared storage."""
import concurrent.futures, json, os, threading, time
from pathlib import Path
import httpx

R = Path('/cpfs01/pnx/power_agent')
D = R / 'artifacts/new_benchmarks_round537_20261106'
DEST = R / 'third_party/SaaS-Bench/docker/images'
LOCK = threading.Lock()
STATE = {}

def update(name, **values):
    with LOCK:
        STATE.setdefault(name, {}).update(values)
        p = D / 'saas_downloads.json'
        p.with_suffix('.tmp').write_text(json.dumps(dict(at=time.time(), files=STATE), indent=2))
        p.with_suffix('.tmp').replace(p)

def fetch(row):
    name, size = row['path'], row['size']
    path = DEST / name
    if path.exists() and path.stat().st_size == size:
        update(name, phase='ready', bytes=size, expected=size)
        return
    part = path.with_suffix('.partial')
    for attempt in range(3):
        offset = part.stat().st_size if part.exists() else 0
        update(name, phase='downloading', bytes=offset, expected=size, attempt=attempt+1)
        try:
            url = 'https://huggingface.co/datasets/Marti844/SaaS-Bench-docker/resolve/main/' + name
            with httpx.Client(trust_env=False, follow_redirects=True, timeout=120) as client:
                with client.stream('GET', url, headers={'Range': f'bytes={offset}-'} if offset else {}) as response:
                    response.raise_for_status()
                    if offset and response.status_code != 206:
                        offset = 0
                    with part.open('ab' if offset else 'wb') as stream:
                        last = time.monotonic()
                        for block in response.iter_bytes(4*1024*1024):
                            stream.write(block)
                            offset += len(block)
                            if time.monotonic()-last >= 10:
                                update(name, bytes=offset)
                                last = time.monotonic()
            if part.stat().st_size != size:
                raise RuntimeError('Archive size differs from official file listing')
            part.replace(path)
            update(name, phase='ready', bytes=size)
            return
        except Exception as exc:
            update(name, phase='retrying', error=type(exc).__name__)
            time.sleep(5)
    update(name, phase='download_failed')

def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(key)
    DEST.mkdir(parents=True, exist_ok=True)
    rows = json.loads((D/'saas_image_inventory.json').read_text())['files']
    # Fetch small single-app environments first for the end-to-end pilot.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, sorted(rows, key=lambda row: row['size'])))

if __name__ == '__main__':
    main()
