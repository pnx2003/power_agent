"""Keep paper source references inside the consolidated result archive."""
import json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
REGISTRY=Path('/cpfs01/pnx/paper_results/path_map.json')
def main():
 if not REGISTRY.exists():return
 mappings=sorted(json.loads(REGISTRY.read_text())['mapping'].items(),key=lambda x:-len(x[0]))
 def rewrite(value):
  if isinstance(value,str):
   for old,new in mappings:
    if value==old or value.startswith(old+'/'):return new+value[len(old):]
   return value
  if isinstance(value,list):return [rewrite(v) for v in value]
  if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
  return value
 for path in (P/'data').glob('*.json'):
  value=json.loads(path.read_text());updated=rewrite(value)
  if updated!=value:
   temp=path.with_suffix('.central.tmp');temp.write_text(json.dumps(updated,indent=2));temp.replace(path)
 for path in (P/'data').glob('*.jsonl'):
  temp=path.with_suffix('.central.tmp')
  with path.open() as src,temp.open('w') as dst:
   for line in src:
    if line.strip():dst.write(json.dumps(rewrite(json.loads(line)))+'\n')
  temp.replace(path)
if __name__=='__main__':main()
