#!/usr/bin/env python3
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
