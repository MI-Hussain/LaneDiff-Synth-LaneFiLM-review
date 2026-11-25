#!/usr/bin/env python3
"""Build a private, relocatable LaneDiff-Synth/LaneFiLM review archive on the DGX.

Standard-library packaging; optional NumPy/CPU-PyTorch smoke check. No training,
generator execution, checkpoint loading, dependency installation or GPU calls.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['GIT_OPTIONAL_LOCKS'] = '0'
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import ast
import csv
import datetime
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True
DEFAULT_REPO = Path('/mnt/raid0/hussain/diffusion_motion')
DEFAULT_AUDIT = Path('/mnt/raid0/hussain/lanefilm_review_audit')
DEFAULT_RUN = ('analysis/v43_r6_b/'
    'full_10k_three_stream_clearance_l020_single_gpu_bs64_100ep_v1/run_manifest.json')
ROOT_NAME = 'LaneDiff-Synth_LaneFiLM_v1'
BLOCKED = re.compile(r'(?:^|[/_\-])(nuplan|nuscenes|navsim|argoverse|av2|native_adapters?)(?:[/_\-]|$)', re.I)
ASSET_SUFFIXES = {'.json','.npy','.npz','.csv','.txt','.png','.jpg','.jpeg','.svg','.bin','.pcd','.ply'}
CODE_SUFFIXES = {'.py','.json','.yaml','.yml','.toml','.ini','.cfg','.txt','.md','.sh'}
KNOWN_PIN = {
    'dataset_name': 'lane_diff_synth_v4_3_hard_10k_v1',
    'summary_sha256':'6bd73f7ac036d501f7004de656ac8d26bf5bd6c500898ae8f59f40b449e34147',
    'manifest_sha256':'0cf8374cd463628d4229db0cf6afae3f213ace00d64a2b0602cd42d4ddfb0462',
    'bounds_min':[-12.330513000488281,-66.88532257080078],
    'bounds_max':[132.10653686523438,66.89347839355469],
    'model_bounds_min':[-8.0,-61.375431060791016],
    'model_bounds_max':[133.46884155273438,64.96400451660156],
    'source':'18-20 November 2026 current-source audit receipts; not historical certification'}

def require(ok, message):
    if not ok: raise RuntimeError(message)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def inside(path, base):
    try: Path(path).resolve().relative_to(Path(base).resolve()); return True
    except ValueError: return False

def csv_write(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)

def safe_relative(value):
    p = PurePosixPath(str(value).replace('\\','/'))
    require(not p.is_absolute() and '..' not in p.parts, 'Unsafe relative path: '+str(value))
    require(str(p) not in ('','.','MANIFEST.csv'), 'Invalid payload path: '+str(value))
    return str(p)

def stable_copy(src, dst):
    src, dst = Path(src), Path(dst)
    require(src.is_file(), 'Missing payload file: '+str(src))
    before = src.stat(); dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(str(src), str(dst))
    after = src.stat()
    require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), 'Source changed while copying: '+str(src))
    require(dst.stat().st_size==before.st_size and digest(dst)==digest(src), 'Copy verification failed: '+str(src))
    return digest(dst)

def git(repo, *args):
    p = subprocess.run(['git','-C',str(repo),*args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return p.stdout if p.returncode == 0 else b''

def resolve_record_path(value, repo, record, dataset=None):
    p = Path(os.path.expandvars(os.path.expanduser(str(value))))
    candidates = [p] if p.is_absolute() else [repo/p, record.parent/p] + ([dataset/p] if dataset else [])
    found = []
    for candidate in candidates:
        if candidate.exists() and candidate.resolve() not in [x.resolve() for x in found]: found.append(candidate)
    require(len(found)==1, 'Missing or ambiguous recorded path '+str(value)+': '+str(found))
    return found[0]

def find_run(repo, explicit):
    if explicit:
        p = Path(explicit).expanduser(); p = p if p.is_absolute() else repo/p
        require(p.is_file(), 'Run manifest missing: '+str(p)); return p
    known = repo/DEFAULT_RUN
    if known.is_file(): return known
    candidates=[]
    for p in (repo/'analysis').rglob('run_manifest.json'):
        if BLOCKED.search(str(p.relative_to(repo))): continue
        try: r=read_json(p)
        except (OSError,ValueError): continue
        if r.get('conditioning_variant')=='three_stream_obstacle_film' and 'v4_3' in str(r.get('dataset','')) and not any(t in str(p).lower() for t in ['smoke','debug']): candidates.append(p)
    require(len(candidates)==1, 'Could not uniquely identify the spatial run. Use --run-manifest with an actual run_manifest.json. Candidates: '+str(candidates[:12]))
    return candidates[0]

def locate_data(repo, run_path, run, override):
    if override:
        root=Path(override).expanduser().absolute()
        require(root.is_dir(), 'Dataset override does not exist')
        return root, 'Explicit data location; compare provenance with original run'
    require('dataset' in run, 'Run record has no dataset field')
    root=resolve_record_path(run['dataset'],repo,run_path).absolute()
    require(root.is_dir(), 'Recorded dataset is not a directory')
    return root, 'Located from run_manifest.json dataset field'

def scene_rows(dataset):
    manifest=dataset/'meta/manifest.csv';summary_file=dataset/'meta/dataset_summary.json'
    require(manifest.is_file() and summary_file.is_file(), 'Dataset needs original meta/manifest.csv and meta/dataset_summary.json')
    summary=read_json(summary_file)
    require(int(summary.get('horizon',48))==48, 'Dataset horizon is not 48')
    if 'map_shape' in summary: require(summary['map_shape']==[13,96,96], 'Dataset map shape is not [13,96,96]')
    with manifest.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(rows,'Empty dataset manifest')
    fields=list(rows[0]);path_field=next((k for k in ['path','relative_path','file_path','filename','file'] if k in fields),None)
    require(path_field,'No scene path column found; columns: '+str(fields))
    result=[];seen=set()
    for i,row in enumerate(rows):
        raw=row[path_field];p=Path(raw)
        if p.is_absolute():
            # Retain the logical path before following a dataset symlink.
            try: rel=p.relative_to(dataset).as_posix()
            except ValueError: raise RuntimeError('Manifest absolute path is outside selected dataset: '+raw)
        else: rel=safe_relative(raw)
        source=dataset/rel
        require(source.is_file(),'Missing scene from original manifest: '+str(source))
        require(source.suffix.lower()=='.json','Expected JSON scene: '+str(source))
        require(not BLOCKED.search(rel),'Third-party/native payload rejected: '+rel)
        require(rel not in seen,'Duplicate manifest path: '+rel);seen.add(rel)
        split=row.get('split') or row.get('partition') or row.get('subset') or (PurePosixPath(rel).parts[0] if len(PurePosixPath(rel).parts)>1 else '')
        require(bool(split) and '/' not in split and split not in ('.','..'),'Cannot infer split for '+rel)
        expected=row.get('sha256') or row.get('sha256sum') or row.get('file_sha256')
        result.append({'source':source,'source_relative':rel,'split':split,'manifest_row':i,'expected_hash':expected})
    counts=Counter(x['split'] for x in result)
    for split,count in counts.items():
        expected=summary.get('num_'+split, summary.get(split+'_count'))
        if expected is not None: require(count==int(expected),f'{split} count {count} != summary {expected}')
        directory=dataset/split
        if directory.is_dir():
            disk={p.relative_to(dataset).as_posix() for p in directory.rglob('*.json') if p.is_file()}
            listed={x['source_relative'] for x in result if x['split']==split}
            require(disk==listed,'Split directory/manifest mismatch in '+split+' (unlisted/missing JSONs cannot be silently omitted)')
    return result,summary

class Payload:
    def __init__(self, root, repo, audit):
        self.root=root;self.repo=repo;self.audit=audit;self.origins=[];self.gaps=[];self.assets={};self.asset_relocations=[]

    def copy(self, src, relative, role):
        relative=safe_relative(relative);target=self.root/relative
        require(not BLOCKED.search(str(Path(src).resolve())), 'Native/third-party resolved source rejected: '+str(src))
        if target.exists():
            require(digest(target)==digest(src),'Conflicting payload bytes: '+relative);return target
        h=stable_copy(src,target)
        self.origins.append({'payload_path':relative,'source_path':str(src),'source_resolved':str(Path(src).resolve()),
            'source_sha256':h,'source_is_symlink':Path(src).is_symlink(),'role':role})
        return target

    def linked_assets(self, obj, source_scene, destination_scene, location=''):
        """Only relocate declared local file references; never alter numeric geometry."""
        if isinstance(obj,dict): return {k:self.linked_assets(v,source_scene,destination_scene,location+'/'+str(k)) for k,v in obj.items()}
        if isinstance(obj,list): return [self.linked_assets(v,source_scene,destination_scene,location+'/'+str(i)) for i,v in enumerate(obj)]
        if not isinstance(obj,str): return obj
        value=obj[7:] if obj.startswith('file://') else obj
        key=location.rsplit('/',1)[-1].lower()
        looks_like=(key.endswith(('_path','_file','_filename')) or Path(value).suffix.lower() in ASSET_SUFFIXES and ('/' in value or key in {'path','file','filename'}))
        if not looks_like or not value or '://' in value: return obj
        p=Path(value).expanduser()
        source=p if p.is_absolute() else source_scene.parent/p
        if not source.is_file():
            raise RuntimeError('Missing declared local asset '+repr(obj)+' in '+str(source_scene)+' at '+location)
        require(not BLOCKED.search(str(source)),'External/native dataset asset rejected: '+str(source))
        require(not any(x in source.parts for x in ['.ssh','.aws','.config']) and source.name not in ['.env','credentials'], 'Private configuration is not a data asset')
        resolved=source.resolve()
        if resolved not in self.assets:
            rel='data/assets/'+digest(source)[:16]+'/'+source.name
            asset_target=self.copy(source,rel,'linked scene asset');self.assets[resolved]=rel
            if source.suffix.lower()=='.json':
                linked=read_json(source)
                moved=self.linked_assets(linked,source,asset_target)
                if moved!=linked:
                    self.copy(source,'data/original_asset_bytes/'+digest(source)[:16]+'/'+source.name,'unchanged original linked JSON asset')
                    write_json(asset_target,moved)
        target=self.root/self.assets[resolved]
        relocated=os.path.relpath(str(target),str(destination_scene.parent)).replace(os.sep,'/')
        self.asset_relocations.append({'scene':str(destination_scene.relative_to(self.root)),'json_pointer':location,'original_value':obj,'portable_value':relocated,'asset_payload':self.assets[resolved]})
        return relocated

def copy_scenes(payload, rows):
    index=[];ids=set()
    for n,row in enumerate(rows):
        src=row['source'];h=digest(src)
        if row['expected_hash']: require(h.lower()==row['expected_hash'].lower(), 'Original manifest hash mismatch: '+str(src))
        scene=read_json(src)
        require(isinstance(scene,dict) and 'lanes' in scene,'Scene lacks lane geometry: '+str(src))
        ref=scene.get('expert_trajectory',scene.get('expert_traj',scene.get('full_expert_polyline')))
        require(isinstance(ref,list) and len(ref)>=2,'Scene lacks a reference path: '+str(src))
        ident=str(scene.get('scenario_id',scene.get('scene_id',src.stem)))
        require(ident not in ids,'Duplicate scene ID across documented splits: '+ident);ids.add(ident)
        rel='data/dataset/'+row['source_relative'];dst=payload.copy(src,rel,'original scene JSON')
        portable=payload.linked_assets(scene,src,dst)
        if portable!=scene:
            original='data/original_scene_bytes/'+row['source_relative']
            payload.copy(src,original,'unchanged original for relocated scene')
            write_json(dst,portable)
        else: original=rel
        index.append({'split':row['split'],'scene_id':ident,'scene_file':rel,'source_relative':row['source_relative'],
            'original_file':original,'source_sha256':h,'payload_sha256':digest(dst),'manifest_row':row['manifest_row']})
        if n==0 or (n+1)%1000==0 or n+1==len(rows): print(f'COPY_SCENES {n+1}/{len(rows)}',flush=True)
    return index

def copy_original_splits(payload, repo, dataset, run_path, run, index):
    for p in sorted((dataset/'meta').rglob('*')):
        if p.is_file(): payload.copy(p,'data/dataset/meta/'+p.relative_to(dataset/'meta').as_posix(),'original dataset metadata')
    lists=[]
    for key,value in run.items():
        if not isinstance(value,str) or not (key.endswith('indices_file') or key.endswith('split_file') or key.endswith('manifest_file')):continue
        try: source=resolve_record_path(value,repo,run_path,dataset)
        except RuntimeError as e: payload.gaps.append(str(e));continue
        dest='data/splits/original/'+key+'/'+source.name;payload.copy(source,dest,'original recorded split list')
        split='train' if key.startswith('train') else str(run.get('eval_split','eval')) if key.startswith(('eval','val','test')) else None
        rows=sorted([r for r in index if r['split']==split],key=lambda r:r['source_relative'])
        record={'key':key,'file':dest,'split':split,'validated_indices':False}
        try:
            values=read_json(source) if source.suffix=='.json' else [int(s) for s in source.read_text().splitlines() if s.strip()]
            if isinstance(values,dict): values=values.get('indices')
            if isinstance(values,list) and all(type(x) is int for x in values):
                require(len(values)==len(set(values)),'Duplicate indices in '+str(source))
                require(all(0<=x<len(rows) for x in values),'Split index out of range in '+str(source))
                record.update(validated_indices=True,index_count=len(values),ordered_scene_ids=[rows[x]['scene_id'] for x in values])
            else: payload.gaps.append('Original split list preserved but its schema was not index-validated: '+str(source))
        except (ValueError,TypeError) as e: payload.gaps.append('Original split list parse not tested: '+str(e))
        lists.append(record)
    for split in sorted({r['split'] for r in index}):
        selected=[r for r in index if r['split']==split]
        target=payload.root/'data/splits'/f'{split}.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    write_json(payload.root/'data/splits/ORIGINAL_SPLIT_LIST_STATUS.json',lists)
    return lists

def version_match(data, role):
    text=data.decode('utf-8',errors='replace')
    if role=='generator': return 'construction_valid_v43_no_repair' in text and 'construction_valid_spatial_v44_no_repair' not in text
    return 'three_stream_obstacle_film' in text and 'validate_spatial_v44_contract' not in text and 'Spatial V4.4 trainer' not in text

def recover_entry(repo, audit, relative, role, root):
    """Search current file, bounded local snapshots and Git history without executing source."""
    candidates={};searched=[]
    source=repo/relative
    if source.is_file():
        b=source.read_bytes();searched.append({'source':'working_tree','matches_version_signature':version_match(b,role)})
        if version_match(b,role):candidates[hashlib.sha256(b).hexdigest()]={'bytes':b,'origin':str(source),'commit':None}
    if audit.is_dir():
        # Audit snapshots can have prefixed/dated names rather than the original basename.
        audit_candidates=[p for p in audit.rglob('*.py') if p.name==Path(relative).name or
            (role=='generator' and 'generat' in p.name.lower()) or
            (role=='trainer' and ('train_v43' in p.name.lower() or 'train_v4_3' in p.name.lower()))]
        for p in audit_candidates:
            if not p.is_file() or BLOCKED.search(str(p.relative_to(audit))) or p.stat().st_size>3_000_000:continue
            b=p.read_bytes()
            if version_match(b,role):candidates.setdefault(hashlib.sha256(b).hexdigest(),{'bytes':b,'origin':str(p),'commit':None})
    commits=git(repo,'log','--all','-n','80','--format=%H','--',relative).decode().splitlines()
    for commit in commits:
        b=git(repo,'show',commit+':'+relative)
        if b and version_match(b,role):candidates.setdefault(hashlib.sha256(b).hexdigest(),{'bytes':b,'origin':relative,'commit':commit})
    records=[]
    for i,(h,item) in enumerate(sorted(candidates.items())):
        target=(Path('generator') if role=='generator' else Path('lanefilm/recovered_entries'))/('candidate_'+str(i+1).zfill(2))/relative
        p=root/target;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(item['bytes'])
        records.append({'payload':target.as_posix(),'sha256':h,'origin':item['origin'],'git_commit':item['commit'],
            'status':'Version-signature-compatible recovered source; exact producer/run binding unestablished'})
    return {'role':role,'relative_path':relative,'working_tree_exists':source.is_file(),
        'working_tree_version_signature_matches':version_match(source.read_bytes(),role) if source.is_file() else False,
        'git_versions_examined':len(commits),'candidates':records,
        'exact_historical_binding_established':False,
        'recovery_status':'RECOVERED_CANDIDATE' if len(records)==1 else 'AMBIGUOUS_CANDIDATES' if records else 'ORIGINAL_VERSION_NOT_RECOVERED'}

def copy_recorded_configs(payload, run_path, run, dataset):
    """Retain explicitly referenced text configs/settings; never read a checkpoint."""
    for key,value in run.items():
        if not isinstance(value,str) or not any(w in key.lower() for w in ['config','generator','trainer','source_manifest']):continue
        if Path(value).suffix.lower() not in CODE_SUFFIXES:continue
        try:
            source=resolve_record_path(value,payload.repo,run_path,dataset)
            if source.is_file():payload.copy(source,'configs/referenced/'+key+'/'+source.name,'configuration explicitly referenced by original run')
        except RuntimeError as error:payload.gaps.append(str(error))

def copy_code(payload):
    repo=payload.repo;files=[]
    # Original spatial source only, never the later model-pair/adapters or external datasets.
    for directory in ['core','utils','config']:
        p=repo/directory
        if p.is_dir(): files.extend(x for x in p.rglob('*') if x.is_file() and x.suffix.lower() in CODE_SUFFIXES and '__pycache__' not in x.parts and not BLOCKED.search(x.relative_to(repo).as_posix()))
    for name in ['train/train_v43_pilot_r5.py','train/evaluate_multilane_diffusion.py',
                 'analysis/evaluate_v43_pilot_k1.py','analysis/v44_spatial_metrics.py',
                 'scripts/generate_lanediff_synth_v4_3_hard.py','scripts/generate_lane_diff_synth_v3.py']:
        if (repo/name).is_file(): files.append(repo/name)
        else:payload.gaps.append('Source not found: '+name)
    for p in sorted(set(files)):
        rel=p.relative_to(repo).as_posix()
        target=('generator/current/'+rel) if rel.startswith('scripts/generate_') else 'lanefilm/'+rel
        payload.copy(p,target,'recovered spatial source snapshot')
    for required in ['core/datasets/multilane_json_dataset.py','core/networks/embedUnet.py']:
        require((payload.root/'lanefilm'/required).is_file(),'Required recovered source is missing: '+required)
    statuses=[recover_entry(repo,payload.audit,'scripts/generate_lanediff_synth_v4_3_hard.py','generator',payload.root),
              recover_entry(repo,payload.audit,'train/train_v43_pilot_r5.py','trainer',payload.root)]
    for s in statuses:
        if s['recovery_status']!='RECOVERED_CANDIDATE':payload.gaps.append(s['role']+': '+s['recovery_status'])
    write_json(payload.root/'configs/SOURCE_RECOVERY.json',statuses)
    for p in repo.iterdir():
        if p.is_file() and (p.name.startswith(('requirements','environment','LICENSE','NOTICE','CITATION')) or p.name in ['pyproject.toml','setup.py','setup.cfg']):
            payload.copy(p,'configs/original_repository/'+p.name,'original dependencies or license metadata')
    write_json(payload.root/'configs/CODE_VERSION.json',{
        'git_head':git(repo,'rev-parse','HEAD').decode().strip() or None,
        'tracked_working_tree_status':git(repo,'status','--porcelain=v1','--untracked-files=no').decode(),
        'status':'Recovered spatial implementation; exact headline constructor/checkpoint binding remains unresolved.',
        'v1_meaning':'First review package, not a new dataset generation version',
        'checkpoint_status':'NOT_INCLUDED: no independently established configuration/checkpoint/result chain',
        'source_recovery':statuses})
    return statuses

def profile(run, dataset):
    matches=(digest(dataset/'meta/dataset_summary.json')==KNOWN_PIN['summary_sha256'] and digest(dataset/'meta/manifest.csv')==KNOWN_PIN['manifest_sha256'])
    return {'horizon':48,'map_resolution':96,'map_channels':13,
        'representation':run.get('representation','relative_start'),'margin_m':8.,
        'bounds_source':'Previously audited current-source bounds; exact summary+manifest hashes matched' if matches else 'One-scene demonstration bounds only; historical full-dataset bounds unverified',
        'bounds':[KNOWN_PIN['bounds_min'],KNOWN_PIN['bounds_max']] if matches else None,
        'model_bounds':[KNOWN_PIN['model_bounds_min'],KNOWN_PIN['model_bounds_max']] if matches else None,
        'model':{'input_dim':2,'global_cond_dim':128,'diffusion_step_embed_dim':256,
            'down_dims':[256,512,1024],'kernel_size':5,'n_groups':8,
            'is_cnn':True,'conditioning_variant':'three_stream_obstacle_film',
            'conditioning_groups':run.get('conditioning_groups'),
            'network_config':{'cnn_config':{'image_size':96,'in_channels':13,'output_dim':128},
                'obstacle_pyramid_kernels':[3,7,15],'obstacle_film_locations':['mid','up']}},
        'constructor_status':'Review reconstruction values; n_groups=8 is explicit and not historically certified',
        'checkpoint_included':False}

VERIFY_TOOL = r'''#!/usr/bin/env python3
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
'''

OPEN_TOOL = r'''#!/usr/bin/env python3
"""Open a real JSON scene and write a dependency-free SVG/HTML preview."""
import argparse,csv,html,json,math
from pathlib import Path
def preview(root,out,scene=None):
 root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 with (root/'data/scene_index.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 if scene:
  matches=[r for r in rows if scene in [r['scene_id'],r['scene_file'],Path(r['scene_file']).name]]
  assert len(matches)==1,'Choose one exact scene ID or relative scene file'
  row=matches[0]
 else:row=next((r for r in rows if r['split']=='train'),rows[0])
 p=root/row['scene_file'];sc=json.loads(p.read_text())
 lanes=sc['lanes'];ref=sc.get('expert_trajectory',sc.get('expert_traj',sc.get('full_expert_polyline')))
 points=[q for lane in lanes for q in lane['centerline']]+ref
 xmin=min(q[0] for q in points)-5;xmax=max(q[0] for q in points)+5;ymin=min(q[1] for q in points)-5;ymax=max(q[1] for q in points)+5
 def xy(q):return ((q[0]-xmin)*1000/(xmax-xmin),650-(q[1]-ymin)*650/(ymax-ymin))
 def polyline(arr,color,width=2):return '<polyline fill="none" stroke="'+color+'" stroke-width="'+str(width)+'" points="'+' '.join('%.3f,%.3f'%xy(q) for q in arr)+'"/>'
 parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 650"><rect width="1000" height="650" fill="#fff"/>']
 for lane in lanes:
  for k in ['left_boundary','right_boundary']:
   if lane.get(k):parts.append(polyline(lane[k],'#999',1))
  parts.append(polyline(lane['centerline'],'#24558a',1.7))
 parts.append(polyline(ref,'#17823e',3))
 for point,color in [(sc.get('ego_start',ref[0]),'#111'),(sc.get('goal',ref[-1]),'#b83e27')]:
  x,y=xy(point);parts.append('<circle cx="%.3f" cy="%.3f" r="5" fill="%s"/>'%(x,y,color))
 parts.append('</svg>');svg=''.join(parts);(out/'scene.svg').write_text(svg)
 title=html.escape(row['scene_id']);page='<html><meta charset="utf-8"><title>'+title+'</title><body style="font:16px sans-serif;max-width:1100px;margin:30px auto"><h1>'+title+'</h1><p>Actual packaged source geometry. Blue: centerlines. Gray: boundaries. Green: designated reference. Start: black; goal: red. Axes are scaled to fit independently; inspect world JSON for metric distances.</p>'+svg+'<p>Scene: '+html.escape(row['scene_file'])+'</p><p>Generator and source history: configs/SOURCE_RECOVERY.json and generator/GENERATION_TRACE.md. Loader/model trace: lanefilm/READING_TRACE.md.</p></body></html>'
 (out/'scene.html').write_text(page,encoding='utf-8')
 return {'status':'PASS_REAL_SCENE_JSON_AND_REFERENCE_READ','scene_id':row['scene_id'],'scene_file':row['scene_file'],'reference_points_stored':len(ref),'lanes':len(lanes),'preview':'scene.html'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--out',default='review_preview');p.add_argument('--scene');a=p.parse_args();print(json.dumps(preview(a.root,a.out,a.scene),indent=2))
'''

SMOKE_TOOL = r'''#!/usr/bin/env python3
"""One extracted real scene, original loader and optional random-weight CPU forward only."""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,importlib,importlib.util,json,shutil,sys,tempfile,traceback,types
from pathlib import Path
sys.dont_write_bytecode=True
def smoke(root,out,skip_model=False):
 root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 report={'map_status':'UNTESTED','model_status':'UNTESTED','optimizer_steps':0,'checkpoint_loaded':False,'training_jobs':0,'gpu_api_calls':0}
 try:
  import numpy as np
  import torch
 except ImportError as error:
  report.update(map_status='UNTESTED_MISSING_DEPENDENCY',model_status='UNTESTED_MISSING_DEPENDENCY',error=str(error));return report
 if torch.version.cuda is not None:
  report.update(map_status='UNTESTED_REQUIRES_CPU_TORCH_ENVIRONMENT',model_status='UNTESTED_REQUIRES_CPU_TORCH_ENVIRONMENT');return report
 torch.set_num_threads(1);torch.manual_seed(20261124)
 report.update(torch_version=torch.__version__,numpy_version=np.__version__)
 profile=json.loads((root/'configs/review_profile.json').read_text())
 with (root/'data/scene_index.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 row=next((r for r in rows if r['split']=='train'),rows[0]);report['scene_id']=row['scene_id']
 source=root/row['scene_file']
 try:
  # ReviewImportBootstrapFix1: bind packaged core before importing the dataset.
  code=root/'lanefilm'
  for name,relative in [('core','core'),('core.networks','core/networks'),('core.datasets','core/datasets')]:
   package=types.ModuleType(name);package.__path__=[str(code/relative)];sys.modules[name]=package
  sys.path.insert(0,str(code))
  path=root/'lanefilm/core/datasets/multilane_json_dataset.py'
  spec=importlib.util.spec_from_file_location('_review_spatial_loader',path);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  cls=getattr(module,'MultiLaneJsonDataset')
  # A bounded input copy is made ONLY from the extracted archive, never the DGX source.
  with tempfile.TemporaryDirectory(prefix='review_scene_',dir=str(out)) as single:
   # Resolve relocated assets as absolute extracted paths in this temporary-only input view.
   sc=json.loads(source.read_text());relocations=json.loads((root/'data/ASSET_RELOCATIONS.json').read_text())
   for r in relocations:
    if r['scene']!=row['scene_file']:continue
    obj=sc;keys=r['json_pointer'].strip('/').split('/')
    for key in keys[:-1]:obj=obj[int(key)] if isinstance(obj,list) else obj[key]
    key=keys[-1];obj[int(key) if isinstance(obj,list) else key]=str(root/r['asset_payload'])
   Path(single,source.name).write_text(json.dumps(sc))
   ds=cls(dataset_dir=single,horizon=48,map_resolution=96,use_cache=False,cache_dir=str(out/'unused_cache'),
       bounds=profile['bounds'],model_bounds=profile['model_bounds'],representation=profile['representation'])
   item=ds[0];m=item['map'];target=item['sample']
   assert tuple(m.shape)==(13,96,96) and tuple(target.shape)==(48,2)
   assert torch.isfinite(m).all() and torch.isfinite(target).all()
   sc=ds.scenarios[0];expert=ds._expert(sc);start,_=ds._start_goal(sc,expert)
   restored=ds.model_to_world_xy(ds.unnormalize_xy(target.numpy()),start)
   assert float(np.max(np.abs(restored-expert)))<0.001
   np.save(out/'map_13x96x96.npy',m.numpy());np.save(out/'reference_world_48x2.npy',expert)
   # A channel-4 SVG opens in a browser without matplotlib or a notebook server.
   cells=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">']
   for i in range(96):
    for j in range(96):
     c=int(np.clip(m[4,i,j].item(),0,1)*255);cells.append('<rect x="%d" y="%d" width="1" height="1" fill="rgb(%d,%d,%d)"/>'%(j,95-i,c,c,c))
   cells.append('</svg>');(out/'centerline_field.svg').write_text(''.join(cells))
   report.update(map_status='PASS_ORIGINAL_LOADER_REAL_SCENE',map_shape=list(m.shape),reference_shape=list(expert.shape),
       loader_class=cls.__name__,bounds_source=profile['bounds_source'],cache_used=False)
 except Exception as error:
  report.update(map_status='FAILED_ORIGINAL_LOADER',model_status='UNTESTED_MAP_FAILURE',error=repr(error),traceback=traceback.format_exc());return report
 if skip_model:report['model_status']='UNTESTED_EXPLICIT_SKIP';return report
 try:
  model_module=importlib.import_module('core.networks.embedUnet')
  model=model_module.ConditionalUnet1D(**profile['model']).cpu().eval()
  assert len(model.down_modules)==3 and len(model.up_modules)==2
  with torch.inference_mode():output=model(sample=torch.zeros(1,48,2),timestep=torch.tensor([0]),map_cond=m.unsqueeze(0))
  assert tuple(output.shape)==(1,48,2) and torch.isfinite(output).all()
  report.update(model_status='PASS_RANDOM_WEIGHT_CPU_SHAPE_ONLY',output_shape=list(output.shape),
      parameters=sum(p.numel() for p in model.parameters()),down_stages=len(model.down_modules),up_stages=len(model.up_modules),historical_constructor_certified=False)
 except Exception as error:
  report.update(model_status='UNTESTED_OR_FAILED_MODEL_INTEGRATION',model_error=repr(error),model_traceback=traceback.format_exc())
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--out',default='cpu_smoke');p.add_argument('--skip-model',action='store_true');a=p.parse_args()
 r=smoke(a.root,a.out,a.skip_model);Path(a.out).mkdir(parents=True,exist_ok=True);Path(a.out,'SMOKE_RESULT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
'''

def write_tools(root):
    for name,text in [('verify_release.py',VERIFY_TOOL),('open_scene.py',OPEN_TOOL),('smoke_scene.py',SMOKE_TOOL)]:
        p=root/'tools'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')

def write_manifest(root):
    rows=[]
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.relative_to(root).as_posix()!='MANIFEST.csv':
            require(not p.is_symlink(),'Unmaterialized symlink in payload: '+str(p))
            rows.append({'relative_path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)})
    csv_write(root/'MANIFEST.csv',rows)

def zip_build(root,target):
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,ROOT_NAME+'/'+p.relative_to(root).as_posix())
    with zipfile.ZipFile(target) as z:require(z.testzip() is None,'ZIP CRC test failed')

def fresh_extract(archive,parent):
    out=Path(tempfile.mkdtemp(prefix='fresh_extract_',dir=str(parent)))
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():safe_relative(info.filename)
        z.extractall(out)
    return out/ROOT_NAME

def child_json(script,root,*args):
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1'
    command=[sys.executable,'-B',str(root/'tools'/script),'--root',str(root),*map(str,args)]
    p=subprocess.run(command,cwd=str(root),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=False)
    require(p.returncode==0,'Extracted-copy command failed: '+' '.join(command)+'\n'+p.stderr[-6000:]+'\n'+p.stdout[-4000:])
    try: value=json.loads(p.stdout)
    except ValueError:
        start=p.stdout.rfind('\n{');start=start+1 if start>=0 else p.stdout.find('{')
        value=json.loads(p.stdout[start:])
    return value,command,p.stderr

def write_guides(root,contract,statuses,verification=None):
    for directory in ['generator','lanefilm','configs','tools','verification']:(root/directory).mkdir(parents=True,exist_ok=True)
    counts=contract['scene_counts'];code_status='Recovered spatial implementation; the exact historical headline constructor/checkpoint binding remains unresolved.'
    brief=({'zip_crc':verification['archive_crc'],'payloads':verification['fresh_extracted_payloads']['status'],
        'scene_counts':verification['fresh_extracted_payloads']['scene_counts'],
        'real_scene':verification['real_scene_preview']['scene_id'],
        'map_check':verification['cpu_smoke']['map_status'],'model_check':verification['cpu_smoke']['model_status'],
        'optimizer_steps':0} if verification else None)
    results=json.dumps(brief,indent=2) if brief else 'Verification is performed on a fresh extraction before final delivery.'
    readme=f'''# LaneDiff-Synth and LaneFiLM review package v1

For Professor Yong-Gu Lee. This is a private first review release; v1 names this
package, not a new dataset version. {code_status}

## What is included

Actual scene JSONs, original reference polylines, source metadata and original
recorded split lists are included. Scene IDs and filenames are preserved.
Source data version: {contract['dataset_name']}. Counts: {json.dumps(counts)}.
Dataset location was resolved from the selected run configuration, not guessed
from a similarly named folder. `configs/original_run_manifest.json` is unchanged.
`configs/DATA_CONTRACT.json` explains the historical/current metadata mismatch.
No native driving-planner adapters, third-party dataset or pretrained weight is included.

`data/dataset/` contains the scenes and original meta files;
`data/splits/` contains portable lists plus untouched original index lists;
`generator/` contains current/recovered generator candidates with settings and status;
`lanefilm/` contains the loader, field construction, model, training/evaluation sources;
`configs/` contains original records, dependency inventory and explicit review profile.
`MANIFEST.csv` records relative path, byte size and SHA-256 of every payload file
except itself. ZIP integrity and extracted payload hashes are checked separately.

## Open one real scene and trace the code

From this extracted folder, these commands do not depend on the original DGX paths:

```bash
python -B tools/verify_release.py --root .
python -B tools/open_scene.py --root . --out ../review_preview
python -B tools/smoke_scene.py --root . --out ../cpu_smoke
```

Open `../review_preview/scene.html` in a browser. It displays actual source
centerlines, boundaries and the designated reference. `cpu_smoke` contains
`map_13x96x96.npy`, `reference_world_48x2.npy`, `centerline_field.svg` and a status
JSON if the original loader/dependencies worked. The model result is a
random-weight output-shape test, not a planner result. There is no checkpoint,
training, gradient update, generator execution or GPU process interaction.
Map/scene plots are inspection views, not manuscript performance evidence.
To inspect another scene, add `--scene EXACT_SCENE_ID` to `open_scene.py`.

The JSON reference is read by `MultiLaneJsonDataset._expert`; `_lanes`,
`_start_goal`, `_lane_fields` and `_condition_map` build thirteen semantic fields.
`_build_item` yields `[13,96,96]` map and `[48,2]` normalized path. The recovered
`ConditionalUnet1D` consumes `[1,48,2]` noisy paths and the map and predicts
`[1,48,2]` noise. It does not assign physical time. See `lanefilm/READING_TRACE.md`.
The centerline field is Gaussian proximity to stored vertices, sigma 0.8 m.

If dependencies are missing, the dependency-free JSON/preview/hash checks still
work. Read the recorded status rather than assuming the model was tested.
Do not install packages automatically or run a training script to view a scene.

## Generation and historical scope

Read `generator/GENERATION_TRACE.md` and `configs/SOURCE_RECOVERY.json`.
Working filenames mentioning v4.3 can contain later V4.4 code. Version-compatible
Git/audit candidates, if found, are retained with hashes and commits; they are
not certified as the exact producer. Sources are not executed or regenerated.
The original stored geometries/references are the release data.
Training/evaluation entry points are supplied for inspection. Their complete
production execution is untested; a current Spatial V4.4 guard must not be
removed to run V4.3 data. The review profile declares GroupNorm groups=8 as a
reconstruction choice. No unsupported checkpoint has been bundled.

The current-source evaluator's trimmed-P95 heading statistic must not be
silently equated with a historical maximum-based manuscript definition.
SSR, later spatial diagnostics and native simulation scores are distinct.

If a scene referenced a local asset, its bytes are included and the location is
recorded in `data/ASSET_RELOCATIONS.json`. Only copied path strings are relocated;
numeric geometry is unchanged. Unchanged originals of rewritten scenes are
retained in `data/original_scene_bytes/`. Source and portable hashes are separate.
Reference paths embedded in JSON remain embedded; no reconstruction replaces them.

## Checks recorded on the packaging machine

```json
{results}
```

Exact invocations and Python dependency versions are recorded under
`verification/` and `configs/DEPENDENCIES.json`. Original sources are read-only.
The final ZIP is extracted again and all final payload hashes/split identities
are checked. The CPU result from the first extraction applies to the same code,
scene and profile bytes; it is not needlessly rerun after documentation is added.
Read `verification/GAPS.md` for missing files, unresolved source history and
untested stages. This is a review release, not historical certification or
submission/training clearance. No license or public redistribution right is
invented; original license files, when available, are preserved.

## Private GitHub handoff

See `GITHUB_UPLOAD.md`. No repository is created and nothing is pushed by the
packager. Keep the first review private. Review the source/license notes and
size report before deciding how to store the full dataset. Supply the final ZIP
with its receipt/checksum; a Git LFS pointer alone is not the actual dataset.
'''
    (root/'README.md').write_text(readme,encoding='utf-8')
    (root/'lanefilm/READING_TRACE.md').write_text('''# Source reading order

1. `../configs/original_run_manifest.json`: recorded dataset, variant, split
   index lists and relative-start convention. Compare current metadata identity.
2. `core/datasets/multilane_json_dataset.py::MultiLaneJsonDataset`: constructor,
   `_expert`, `_lanes`, `_start_goal`, `_compute_bounds`, `_compute_model_bounds`.
3. `_lane_fields`, `_condition_map`, `_build_item`, `normalize_xy`,
   `world_to_model_xy`, `model_to_world_xy`: source JSON to 13-field map and path.
4. `core/networks/embedUnet.py::ConditionalUnet1D`: route/geometry/obstacle encoders,
   joint per-residual-block FiLM; 3 down and 2 up stages in the reviewed candidate.
5. `core/networks/CNN.py`, `helpers.py`, `core/trainer/` and `core/diffusion/`:
   encoders, residual operations, losses and reverse scheduler.
6. `train/` and `analysis/evaluate_v43_pilot_k1.py`: training and inference/evaluation
   sources. Their presence is not proof of historical binding or an executable
   matching training contract. `../configs/SOURCE_RECOVERY.json` flags versions.

The convenience scripts in `../tools/` are new packaging aids. They are not the
original training implementation and do not alter it. The CPU smoke test uses
the copied loader/model, no checkpoint, no cache and one real extracted scene.
''',encoding='utf-8')
    (root/'generator/GENERATION_TRACE.md').write_text('''# Scene and reference generation

The original scene JSON contains `generation_method`, scenario class, requested
construction level, lane source/target IDs, centerline/boundary polylines,
`full_expert_polyline` and the designated compatibility reference keys.
The unchanged dataset summary records seeds and horizon. Inspect the actual
settings in `../data/dataset/meta/dataset_summary.json` and the preserved run.

`../configs/SOURCE_RECOVERY.json` records whether current sources, local audit
copies or bounded Git history yielded V4.3-compatible generator/trainer text.
`candidate_XX/` sources are recovered candidates, not certified exact producers.
`current/` preserves current generator text, which may instead be V4.4. Inspect
lane construction, reference resampling and finalization/rejection functions.
No source is executed by this package builder; scene geometry is not regenerated.
If the original producer cannot be located, that missing link is documented,
and no bit-for-bit regeneration command is invented.
''',encoding='utf-8')
    (root/'GITHUB_UPLOAD.md').write_text('''# Private review upload guidelines

1. Read README, SOURCE_RECOVERY and verification/GAPS.md. Use a private repository
   for the professor's first review. Publication and licensing are separate decisions.
2. Extract the verified ZIP into a new folder; do not initialize Git in original runs.
3. Inspect `verification/GITHUB_SIZE_REPORT.json`. GitHub blocks normal Git files
   larger than 100 MiB. Do not blindly commit the large ZIP or checkpoint files.
   Use Git LFS or an access-controlled data artifact as appropriate; verify that
   the professor can retrieve the actual scene bytes, not just LFS pointer text.
4. The `.gitattributes` file disables newline conversion so recorded source-data
   hashes survive Git checkout. The manifest should be verified after retrieval.
5. Once you choose a private repository, initialize locally and stage the intended
   folder, review `git diff --cached --stat`, then commit and push to that selected
   repository. These are user-run publication steps, not run by the packager:

```bash
git init
git branch -M main
git add README.md GITHUB_UPLOAD.md MANIFEST.csv .gitattributes .gitignore data generator lanefilm configs tools verification
git diff --cached --stat
git commit -m "Add LaneDiff-Synth and recovered LaneFiLM first review release"
# Set the actual private repository URL you have chosen before pushing.
```

If the size report requires LFS/artifact storage, configure it before `git add`
and adapt the handoff accordingly. Do not make private paths public by accident;
original records intentionally retain provenance paths for the private review.
No open-source license is assigned by this tool. Preserve and review original
license notices and authorship before any public release.

Official references checked 24 November 2026:
https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage
''',encoding='utf-8')
    (root/'.gitattributes').write_text('* -text\n')
    (root/'.gitignore').write_text('__pycache__/\n*.pyc\n*.ckpt\n*.pt\n*.pth\n*.zip\nreview_preview/\ncpu_smoke/\n')

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=DEFAULT_REPO);ap.add_argument('--audit',type=Path,default=DEFAULT_AUDIT)
    ap.add_argument('--run-manifest');ap.add_argument('--dataset-root')
    ap.add_argument('--archive',type=Path,default=Path.home()/'Downloads'/f'{ROOT_NAME}.zip')
    ap.add_argument('--private-destination',default=os.environ.get('PRIVATE_DESTINATION',''))
    ap.add_argument('--skip-model',action='store_true');args=ap.parse_args(argv)
    repo=args.repo.expanduser().resolve();audit=args.audit.expanduser().resolve();archive=args.archive.expanduser().absolute()
    require(repo.is_dir(),'DGX repository is not accessible: '+str(repo))
    require(not archive.exists(),'Preserving existing archive: '+str(archive)+'; choose a different --archive path for another run.')
    require(not inside(archive,repo) and not inside(archive,audit),'Output must be outside the original repository/audit.')
    archive.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='LaneDiff_review_v1_',dir=str(archive.parent)));root=work/ROOT_NAME;root.mkdir()
    payload=Payload(root,repo,audit)
    run_path=find_run(repo,args.run_manifest);run=read_json(run_path)
    require(run.get('conditioning_variant')=='three_stream_obstacle_film','Selected run is not original three-stream spatial LaneFiLM')
    dataset,location_status=locate_data(repo,run_path,run,args.dataset_root)
    require(not inside(archive,dataset),'Output must be outside the original dataset.')
    require(not BLOCKED.search(str(dataset)),'Native/third-party dataset excluded')
    rows,summary=scene_rows(dataset)
    require('v4.4' not in str(summary.get('dataset_name','')).lower(),'This packager targets the reviewed V4.3 spatial source; do not silently substitute V4.4')
    counts=dict(Counter(r['split'] for r in rows))
    for split,key in [('train','train_samples'),(str(run.get('eval_split','eval')),'eval_samples')]:
        if key in run:require(counts.get(split,0)==int(run[key]),'Run sample count differs from the selected source split: '+split)
    planned=sum(r['source'].stat().st_size for r in rows)
    require(shutil.disk_usage(work).free>planned*4+512*1024**2,'Insufficient free space for staging + ZIP + fresh extractions')
    print('DATASET_FROM_RUN_RECORD',dataset,flush=True);print('SCENE_COUNTS',json.dumps(counts),flush=True)
    index=copy_scenes(payload,rows);csv_write(root/'data/scene_index.csv',index)
    splits=copy_original_splits(payload,repo,dataset,run_path,run,index)
    statuses=copy_code(payload)
    copy_recorded_configs(payload,run_path,run,dataset)
    payload.copy(run_path,'configs/original_run_manifest.json','original run configuration')
    current_identity=hashlib.sha256((dataset/'meta/dataset_summary.json').read_bytes()+(dataset/'meta/manifest.csv').read_bytes()).hexdigest()[:16]
    contract={'dataset_name':summary.get('dataset_name',dataset.name),'dataset_path_recorded':run.get('dataset'),
        'dataset_path_used':str(dataset),'location_status':location_status,'scene_counts':counts,
        'current_metadata_identity':current_identity,'historical_recorded_identity':run.get('dataset_identity'),
        'historical_identity_matches_current':current_identity==run.get('dataset_identity'),
        'historical_provenance_certified':False,'original_split_lists':[{k:v for k,v in s.items() if k!='ordered_scene_ids'} for s in splits],
        'horizon':48,'map_shape':[13,96,96],'v1_names_review_package':True}
    if not contract['historical_identity_matches_current']:payload.gaps.append('Historical and current metadata-byte identities differ; historical source equivalence is not certified.')
    payload.gaps.append('No checkpoint included because the historical constructor/configuration/result binding remains unresolved.')
    payload.gaps.append('Training, regeneration, full reverse-sampler planning quality and physical feasibility are untested in this packaging task.')
    write_json(root/'configs/DATA_CONTRACT.json',contract);write_json(root/'configs/review_profile.json',profile(run,dataset));write_json(root/'configs/KNOWN_AUDIT_PIN.json',KNOWN_PIN)
    write_json(root/'data/ASSET_RELOCATIONS.json',payload.asset_relocations)
    payload.copy(Path(__file__).resolve(),'tools/package_lanediff_review_v1.py','new release packaging helper, not original model code')
    write_json(root/'configs/SOURCE_ORIGINS.json',payload.origins)
    dependencies={}
    for name in ['numpy','torch','einops','diffusers','PyYAML','matplotlib','scipy']:
        try:dependencies[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:dependencies[name]=None
    write_json(root/'configs/DEPENDENCIES.json',{'python':sys.version,'packages':dependencies,'environment_modified':False,'automatic_installation':False})
    (root/'verification').mkdir(exist_ok=True)
    write_tools(root);write_guides(root,contract,statuses)
    (root/'verification/GAPS.md').write_text('# Documented gaps\n\n'+'\n'.join('- '+s for s in payload.gaps)+'\n')
    write_manifest(root)
    candidate=work/'candidate.zip';zip_build(root,candidate);extracted=fresh_extract(candidate,work)
    v,cmd,_=child_json('verify_release.py',extracted)
    preview,pcmd,_=child_json('open_scene.py',extracted,'--out',work/'preview')
    extra=['--out',work/'cpu_smoke']+(['--skip-model'] if args.skip_model else [])
    smoke,scmd,stderr=child_json('smoke_scene.py',extracted,*extra)
    verification={'archive_crc':'PASS','fresh_extracted_payloads':v,'real_scene_preview':preview,'cpu_smoke':smoke,
        'commands_executed':[cmd,pcmd,scmd],'source_code_unchanged_by_packager':True,
        'training_jobs':0,'optimizer_steps':0,'native_evaluation_accessed':False}
    write_json(root/'verification/RESULTS.json',verification)
    if smoke['map_status']!='PASS_ORIGINAL_LOADER_REAL_SCENE':payload.gaps.append('Actual loader map check did not pass: '+smoke['map_status'])
    if smoke['model_status']!='PASS_RANDOM_WEIGHT_CPU_SHAPE_ONLY':payload.gaps.append('Model output-shape check did not pass: '+smoke['model_status'])
    for source in [work/'preview',work/'cpu_smoke']:
        if source.is_dir():
            dest=root/'verification'/source.name;shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','review_scene_*'))
    (root/'verification/GAPS.md').write_text('# Documented gaps\n\n'+'\n'.join('- '+s for s in payload.gaps)+'\n')
    size_rows=[{'relative_path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size} for p in root.rglob('*') if p.is_file()]
    write_json(root/'verification/GITHUB_SIZE_REPORT.json',{'estimated_payload_bytes_before_final_documentation':sum(r['bytes'] for r in size_rows),
        'files_over_100_MiB':[r for r in size_rows if r['bytes']>100*1024**2],
        'archive_is_not_a_normal_git_payload':'Keep the full ZIP out of ordinary git commits; choose private LFS/artifact storage as needed'})
    write_guides(root,contract,statuses,verification);write_manifest(root)
    pending=work/'verified_final.zip';zip_build(root,pending);final_extract=fresh_extract(pending,work)
    final_verify,_,_=child_json('verify_release.py',final_extract)
    # The smoke-tested code/data/profile must be byte-identical in the final ZIP.
    for top in ['lanefilm','tools','data']:
        for p in (extracted/top).rglob('*'):
            if p.is_file():require(digest(p)==digest(final_extract/p.relative_to(extracted)), 'Smoke-tested bytes changed before final archive')
    require(digest(extracted/'configs/review_profile.json')==digest(final_extract/'configs/review_profile.json'),'Review profile changed')
    # Exclusive destination creation preserves any pre-existing review archive.
    with pending.open('rb') as src, archive.open('xb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
    require(digest(archive)==digest(pending),'Final archive copy mismatch')
    receipt={'status':'VERIFIED_REVIEW_ARCHIVE_WITH_DOCUMENTED_GAPS','archive':str(archive),'bytes':archive.stat().st_size,
        'sha256':digest(archive),'scene_counts':counts,'code_status':'Recovered spatial implementation; historical headline constructor binding unresolved',
        'checkpoint_included':False,'verification':final_verify,'map_status':smoke['map_status'],'model_status':smoke['model_status'],
        'staging_folder':str(root),'fresh_verified_folder':str(final_extract),'training_jobs':0,'optimizer_steps':0,'upload_status':'NOT_UPLOADED'}
    # Remove only disposable directories made by this invocation, never source runs.
    for disposable in [candidate,pending]:disposable.unlink()
    for disposable in [extracted.parent,final_extract.parent]:shutil.rmtree(disposable)
    receipt['fresh_verified_folder']='Fresh extraction verified and removed; use staging_folder or re-extract archive'
    destination=args.private_destination.strip()
    if destination:
        try:
            if '://' in destination:receipt['upload_status']='PENDING_SERVICE_SPECIFIC_UPLOAD_LOCAL_ARCHIVE_FINISHED';receipt['upload_note']='Provide a private mounted folder or request the service-specific upload; no URL upload guessed.'
            else:
                target=Path(destination).expanduser()
                if target.is_dir():
                    remote=target/archive.name
                    if remote.exists():require(digest(remote)==receipt['sha256'],'Private destination already has different bytes; preserving both files.')
                    else:
                        with archive.open('rb') as src,remote.open('xb') as dst:shutil.copyfileobj(src,dst,4*1024*1024)
                    require(remote.stat().st_size==archive.stat().st_size and digest(remote)==receipt['sha256'],'Private copy verification failed')
                    receipt.update(upload_status='PRIVATE_FOLDER_COPY_VERIFIED',private_path=str(remote.resolve()),private_link=remote.resolve().as_uri())
                else:receipt['upload_status']='PRIVATE_DESTINATION_NOT_WRITABLE_LOCAL_ARCHIVE_FINISHED'
        except (RuntimeError,OSError) as error:
            receipt.update(upload_status='PRIVATE_COPY_FAILED_LOCAL_ARCHIVE_RETAINED',upload_error=str(error))
    write_json(archive.with_suffix('.receipt.json'),receipt)
    archive.with_suffix('.zip.sha256').write_text(receipt['sha256']+'  '+archive.name+'\n')
    print(json.dumps(receipt,indent=2),flush=True)
    if not destination:print('LOCAL_ARCHIVE_FINISHED. Where should the verified ZIP be uploaded? Provide a private folder or private upload destination.',flush=True)
    return receipt

if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,ValueError) as error:
        print('PACKAGING_STOPPED: '+str(error),file=sys.stderr);sys.exit(1)
