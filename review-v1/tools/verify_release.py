#!/usr/bin/env python3
"""Verify all archive payloads and original scene identities using only the standard library."""
import argparse,csv,hashlib,json
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify(root):
 root=Path(root).resolve()
 with (root/'MANIFEST.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
 listed=set()
 for r in rows:
  p=root/r['relative_path'];assert p.is_file(),str(p)
  assert p.resolve().is_relative_to(root) if hasattr(p.resolve(),'is_relative_to') else str(p.resolve()).startswith(str(root)+'/')
  assert p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],r['relative_path'];listed.add(r['relative_path'])
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 assert listed==actual-{'MANIFEST.csv'},'Unlisted or missing payload files'
 with (root/'data/scene_index.csv').open(newline='',encoding='utf-8') as f:index=list(csv.DictReader(f))
 counts={};ids=set()
 for r in index:
  p=root/r['scene_file'];sc=json.loads(p.read_text());ident=str(sc.get('scenario_id',sc.get('scene_id',p.stem)))
  assert ident==r['scene_id'] and ident not in ids;ids.add(ident)
  assert sha(p)==r['payload_sha256'];assert sha(root/r['original_file'])==r['source_sha256']
  counts[r['split']]=counts.get(r['split'],0)+1
 contract=json.loads((root/'configs/DATA_CONTRACT.json').read_text());assert counts==contract['scene_counts']
 for split,n in counts.items():
  rows=[json.loads(s) for s in (root/'data/splits'/f'{split}.jsonl').read_text().splitlines() if s]
  expected=[r['scene_id'] for r in index if r['split']==split]
  assert len(rows)==n and [r['scene_id'] for r in rows]==expected
 for original in json.loads((root/'data/splits/ORIGINAL_SPLIT_LIST_STATUS.json').read_text()):
  if original['validated_indices']:
   p=root/original['file'];v=json.loads(p.read_text()) if p.suffix=='.json' else [int(x) for x in p.read_text().splitlines() if x.strip()]
   if isinstance(v,dict):v=v['indices']
   source=sorted([r for r in index if r['split']==original['split']],key=lambda r:r['source_relative'])
   assert [source[i]['scene_id'] for i in v]==original['ordered_scene_ids']
 return {'status':'PASS_ALL_PAYLOAD_HASHES_AND_SPLIT_IDENTITIES','payload_files':len(listed),'scene_counts':counts,'unique_scene_ids':len(ids)}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));a=p.parse_args();print(json.dumps(verify(a.root),indent=2))
