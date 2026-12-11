"""Extract Gate B COCO-17 pose and analytical angles from REHAB24-6 videos."""
from __future__ import annotations
import argparse, csv, json, shutil, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
DATA=ROOT/"dataset"/"REHAB24-6"

def _rows(data_root=DATA):
    with (Path(data_root)/"Segmentation.csv").open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f,delimiter=";"))

def _keypoints(frame):
    points=frame.get("keypoints",[])
    out=np.zeros((17,3),dtype=np.float32)
    for p in points:
        i=int(p.get("id",-1))
        if 0<=i<17: out[i]=[p.get("x_norm",0),p.get("y_norm",0),p.get("confidence",0)]
    return out

def extract_video(video_id, camera, extra_person, output_dir, video_zip=None, runner_factory=None, data_root=DATA):
    from src.tab3_coach.angles_2d import compute_angles_coco17
    from src.core_vision.mediapipe_tasks_runner import MediaPipeTasksRunner
    output_dir=Path(output_dir); suffix=f"{video_id}-c{camera}.npz"; target=output_dir/suffix
    if video_zip is None: video_zip=Path(data_root)/"videos.zip"
    if runner_factory is None: runner_factory=MediaPipeTasksRunner
    import tempfile
    with zipfile.ZipFile(video_zip) as z:
        # Discover exercise folder containing the recording.
        candidates=[n for n in z.namelist() if n.endswith(f"/{video_id}-Camera{camera}-30fps.mp4") or n.endswith(f"/{video_id}-Camera18-30fps-transposed.mp4")] if camera==18 else [n for n in z.namelist() if n.endswith(f"/{video_id}-Camera17-30fps.mp4")]
        if not candidates: raise FileNotFoundError(f"video member absent for {video_id} camera {camera}")
        member=candidates[0]
        with z.open(member) as src, tempfile.NamedTemporaryFile(suffix=".mp4",delete=False) as f:
            shutil.copyfileobj(src,f); video_path=f.name
    cap=cv2.VideoCapture(video_path); poses=[]
    try:
        # MediaPipeTasksRunner uses internal PersonTracker when num_poses=2 (extra_person==3).
        runner=runner_factory(model_variant="full",num_poses=2 if int(extra_person)==3 else 1)
        i=0
        while True:
            ok,image=cap.read()
            if not ok: break
            result=runner.process_frame(image,frame_index=i,timestamp_ms=int(round(i*1000/30)))
            point=_keypoints(result) if result else np.zeros((17,3),np.float32)
            poses.append(point); i+=1
        runner.close()
    finally:
        cap.release(); Path(video_path).unlink(missing_ok=True)
    pose=np.asarray(poses,dtype=np.float32).reshape(-1,17,3)
    angles=compute_angles_coco17(pose).astype(np.float32)
    valid=(pose[...,2].mean(axis=1)>0).astype(bool)
    np.savez_compressed(target,coco17=pose.astype(np.float16),angles9=angles,valid_mask=valid)
    return {"video_id":video_id,"camera":camera,"frames":len(pose),"path":suffix,"valid_frames":int(valid.sum())}

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--max-videos",type=int); p.add_argument("--workers",type=int,default=1); p.add_argument("--resume",action="store_true"); p.add_argument("--dry-run",action="store_true"); p.add_argument("--data-root",type=Path,default=DATA); p.add_argument("--output-dir",default=str(ROOT/"splits"/"rehab24_gate_b_cache"))
    a=p.parse_args(argv); out=Path(a.output_dir); rows=_rows(a.data_root)
    # Dataset video ID list is sourced from the frozen split metadata, in recording order.
    ids=list(dict.fromkeys(row["video_id"] for row in rows))
    if a.max_videos: ids=ids[:a.max_videos]
    tasks=[]
    for vid in ids:
        subset=[r for r in rows if r["video_id"]==vid]
        for cam in (17,18):
            target=out/f"{vid}-c{cam}.npz"
            if a.resume and target.exists(): continue
            key=f"extra_person_in_cam{cam}"
            extra=3 if any(int(r[key])==3 for r in subset) else 0
            tasks.append((vid,cam,extra))
    if a.dry_run:
        print(json.dumps({"videos":ids,"tasks":[{"video_id":v,"camera":c,"num_poses":2 if e==3 else 1} for v,c,e in tasks],"task_count":len(tasks)},indent=2)); return 0
    out.mkdir(parents=True,exist_ok=True); results=[]
    def work(task): return extract_video(*task,output_dir=out,data_root=a.data_root)
    with ThreadPoolExecutor(max_workers=max(1,a.workers)) as pool: results=list(pool.map(work,tasks))
    manifest_path=out/"manifest.json"; existing=json.loads(manifest_path.read_text(encoding="utf-8")) if a.resume and manifest_path.exists() else {"schema":"REHAB24GateBCache","fps":30,"camera18_rotation_deg":0,"outputs":[]}
    bypath={x["path"]:x for x in existing.get("outputs",[])}; bypath.update({x["path"]:x for x in results}); existing["outputs"]=list(bypath.values())
    manifest_path.write_text(json.dumps(existing,indent=2),encoding="utf-8"); print(json.dumps({"extracted":len(results),"manifest":str(manifest_path)})); return 0
if __name__=="__main__": raise SystemExit(main())
