#!/usr/bin/env python3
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
