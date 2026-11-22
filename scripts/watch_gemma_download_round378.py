"""Record completion of the already-started, direct Hugging Face download."""
import json
import os
from pathlib import Path
import sys
import time

p = Path('/cpfs01/models/google/gemma-4-31B-it')
status = p.with_name(p.name+'.download-status.json')
pid = int(sys.argv[1])
while True:
    index = json.loads((p/'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    complete = all((p/name).is_file() for name in [*shards, 'config.json', 'tokenizer.json', 'tokenizer_config.json'])
    received = sum(x.stat().st_size for x in p.glob('*.safetensors'))
    for path in (p/'.cache/huggingface/download').glob('*.incomplete'):
        try:
            received += path.stat().st_size
        except FileNotFoundError:
            pass  # The downloader just atomically promoted this shard.
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    record = dict(model='google/gemma-4-31B-it', publisher='Google DeepMind', directory=str(p),
                  phase='completed' if complete else 'downloading' if alive else 'interrupted',
                  received_bytes=received, expected_weight_bytes=index['metadata']['total_size'],
                  downloader_pid=pid, proxy_variables_present=[], checked_at=time.time())
    temporary = status.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    temporary.replace(status)
    if complete or not alive:
        break
    time.sleep(30)
