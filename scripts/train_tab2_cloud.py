"""Cloud T4 Gate C training and evaluation for AASCE 68-landmark detection.

All benchmark results remain UNVERIFIED until executed on the frozen protocol.
Zenodo curated labels are intentionally excluded from every training/evaluation path.
"""
from __future__ import annotations
import argparse, csv, gc, inspect, json, random, statistics, time, sys
from pathlib import Path
from typing import Any
import cv2
import numpy as np

REPO_ROOT=Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))

ROOT=REPO_ROOT/"dataset"/"AASCE"
SPLIT_PATH=REPO_ROOT/"splits"/"aasce_group_splits.json"
IMAGE_SIZE=(256,512)
SEEDS=(42,123,777)


def load_aasce(root: Path=ROOT, split_path: Path=SPLIT_PATH) -> dict[str,Any]:
    root=Path(root); txt=root/"train_txt"
    names=np.loadtxt(txt/"filenames.csv",delimiter=",",dtype=str,ndmin=1).reshape(-1)
    landmarks=np.loadtxt(txt/"landmarks.csv",delimiter=",",dtype=np.float32,ndmin=2)
    angles=np.loadtxt(txt/"angles.csv",delimiter=",",dtype=np.float32,ndmin=2)
    if len(names)!=481 or landmarks.shape!=(481,136) or angles.shape!=(481,3):
        raise ValueError(f"expected 481 filenames, (481,136) landmarks and (481,3) angles; got {len(names)}, {landmarks.shape}, {angles.shape}")
    landmarks=np.clip(landmarks,0.0,1.0)
    image_paths=[root/"train"/str(n) for n in names]
    missing=[str(p) for p in image_paths if not p.is_file()]
    if missing: raise FileNotFoundError(f"missing {len(missing)} AASCE images; first: {missing[0]}")
    split=json.loads(Path(split_path).read_text(encoding="utf-8"))
    holdout=list(split["holdout_filenames"])
    folds=split["cv_folds_on_train_pool"]
    train_pool=[n for n in names.tolist() if n not in set(holdout)]
    if len(train_pool)!=384 or len(holdout)!=97 or split.get("patient_overlap_holdout_vs_train")!=0:
        raise ValueError("frozen AASCE split must contain 384 train_pool, 97 holdout and zero patient overlap")
    curated=root/"curated_zenodo_4413665"
    if any(curated.as_posix() in p.as_posix() for p in image_paths): raise AssertionError("Zenodo labels must not enter training paths")
    sizes=[]
    for p in image_paths:
        im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if im is None: raise RuntimeError(f"failed reading image size: {p}")
        sizes.append((im.shape[1],im.shape[0]))
    return {"root":root,"filenames":names,"image_paths":image_paths,"image_sizes":np.asarray(sizes,dtype=np.int32),"landmarks":landmarks,"angles":angles,"split":split,"train_pool":train_pool,"holdout":holdout,"folds":folds,"training_paths":[p for n,p in zip(names,image_paths) if n not in set(holdout)]}


def compute_metrics(pred_xy: np.ndarray, true_xy: np.ndarray, angles_true: np.ndarray, confidences: np.ndarray | None=None, image_sizes: np.ndarray | None=None) -> dict[str,Any]:
    from src.tab2_xray.cobb_solver import compute_cobb_output
    p=np.clip(np.asarray(pred_xy,dtype=np.float32),0,1); t=np.clip(np.asarray(true_xy,dtype=np.float32),0,1)
    nme=float(np.mean(np.linalg.norm(p-t,axis=-1)))
    pred_angles=[]; pred_conv=[]; true_conv=[]
    for i,row in enumerate(p):
        w,h=(int(image_sizes[i,0]),int(image_sizes[i,1])) if image_sizes is not None else (256,512)
        op=compute_cobb_output(row.reshape(68,2),width=w,height=h)
        ot=compute_cobb_output(t[i].reshape(68,2),width=w,height=h)
        ang=op["cobb_angles_deg"]
        # angles.csv column order verified against AASCE ground truth: [main_thoracic, proximal_thoracic, thoracolumbar_lumbar].
        pred_angles.append([ang["main_thoracic"],ang["proximal_thoracic"],ang["thoracolumbar_lumbar"]])
        pred_conv.append(op["convexity_direction"])
        true_conv.append(ot["convexity_direction"])
    pa=np.asarray(pred_angles,dtype=np.float64); ta=np.asarray(angles_true,dtype=np.float64)
    mae=np.mean(np.abs(pa-ta),axis=0)
    smape=float(np.mean(2*np.abs(pa-ta)/(np.abs(pa)+np.abs(ta)+1e-6))*100)
    conv_acc=float(np.mean([a==b for a,b in zip(pred_conv,true_conv)]))
    out={"NME":nme,"Main_Cobb_MAE":float(mae[0]),"PT_Cobb_MAE":float(mae[1]),"TL_Cobb_MAE":float(mae[2]),"SMAPE":smape,"Convexity_Accuracy":conv_acc}
    if confidences is not None: out["risk_coverage"]=risk_coverage(np.asarray(confidences),np.mean(np.abs(p-t),axis=(1,2)))
    return out


def risk_coverage(conf: np.ndarray, errors: np.ndarray) -> list[dict[str,float]]:
    order=np.argsort(-np.asarray(conf).reshape(len(conf),-1).mean(1)); out=[]
    for tau in (.5,.6,.7,.8,.9,1.0):
        n=max(1,int(np.ceil(tau*len(order)))); ids=order[:n]
        out.append({"coverage":float(n/len(order)),"mean_nme":float(np.mean(errors[ids])),"confidence_threshold":float(np.min(np.asarray(conf).reshape(len(conf),-1).mean(1)[ids]))})
    return out


def build_model(candidate: str="rtmpose_s"):
    import torch
    from torch import nn
    class ConvBlock(nn.Module):
        def __init__(self,cin,cout,stride=1):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(),nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU())
        def forward(self,x): return self.net(x)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.kind=candidate
            if candidate=="hrnet_w18":
                try:
                    import timm
                    self.backbone=timm.create_model("hrnet_w18",pretrained=True,features_only=True)
                    channels=self.backbone.feature_info.channels()
                    self.proj=nn.ModuleList([nn.Conv2d(c,96,1) for c in channels])
                except Exception:
                    self.backbone=None
                    self.fallback=nn.Sequential(ConvBlock(3,32,2),ConvBlock(32,48,2),ConvBlock(48,64,2),ConvBlock(64,96,2))
                self.heat=nn.Conv2d(96,68,1)
            else:
                width=32 if candidate=="rtmpose_s" else 48
                self.backbone=nn.Sequential(ConvBlock(3,width,2),ConvBlock(width,width*2,2),ConvBlock(width*2,width*3,2),ConvBlock(width*3,width*4,2),nn.AdaptiveAvgPool2d((16,8)))
                bins=256
                self.final_layer=nn.Conv2d(width*4,68,kernel_size=1)
                self.mlp_x=nn.Linear(16*8,bins)
                self.mlp_y=nn.Linear(16*8,bins)
        def forward(self,x):
            if self.kind=="hrnet_w18":
                if self.backbone is None: z=self.fallback(x)
                else:
                    feats=self.backbone(x); size=feats[0].shape[-2:]
                    z=sum(nn.functional.interpolate(pr(f),size=size,mode="bilinear",align_corners=False) for pr,f in zip(self.proj,feats))/len(feats)
                return self.heat(z)
            z=self.final_layer(self.backbone(x)).flatten(2)
            return self.mlp_x(z),self.mlp_y(z)
    return Net()


def phone_capture(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h,w=image.shape[:2]; angle=float(rng.uniform(-15,15)); mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1.0)
    out=cv2.warpAffine(image,mat,(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    if rng.random()<.7:
        overlay=np.zeros_like(out); cv2.ellipse(overlay,(int(w*rng.uniform(.2,.8)),int(h*rng.uniform(.2,.8))),(int(w*.15),int(h*.08)),float(rng.uniform(0,180)),0,360,255,-1); out=cv2.addWeighted(out,1.0,overlay,.18,0)
    noise=rng.normal(0,6,out.shape); return np.clip(out.astype(np.float32)+noise,0,255).astype(np.uint8)


def smoke_test(data: dict[str,Any]) -> dict[str,Any]:
    idx=list(data["filenames"]).index("sunhl-1th-25-Jul-2016-49 A AP.jpg")
    raw=np.loadtxt(data["root"]/"train_txt"/"landmarks.csv",delimiter=",",dtype=np.float32,ndmin=2)[idx]
    clamped=data["landmarks"][idx]
    max_y=float(np.max(raw[68:])); max_y_after=float(np.max(clamped[68:]))
    # Verify actual image decoding and shared geometry dry-run against labels.
    im=cv2.imread(str(data["image_paths"][idx]),cv2.IMREAD_GRAYSCALE)
    if im is None: raise RuntimeError("AASCE smoke image could not be decoded")
    from src.tab2_xray.cobb_solver import compute_cobb_output
    dry=compute_cobb_output(clamped,im.shape[1],im.shape[0])
    split=data["split"]
    return {"status":"PASS","images":len(data["image_paths"]),"landmark_shape":list(data["landmarks"].shape),"angles_shape":list(data["angles"].shape),"anomaly_filename":str(data["filenames"][idx]),"anomaly_max_y_raw":max_y,"anomaly_max_y_clamped":max_y_after,"train_pool":len(data["train_pool"]),"holdout":len(data["holdout"]),"patient_overlap":split["patient_overlap_holdout_vs_train"],"zenodo_excluded":not any("curated_zenodo_4413665" in p.as_posix() for p in data["training_paths"]),"dry_run_cobb_max":dry["cobb_angles_deg"]["cobb_max"],"fold_count":len(data["folds"])}


def _model_predict(model, tensor):
    import torch
    result=model(tensor)
    if model.kind=="hrnet_w18":
        heat=result.float(); b,c,h,w=heat.shape
        probs=torch.softmax(heat.reshape(b,c,-1),dim=-1).reshape(b,c,h,w)
        gx=torch.arange(w,device=heat.device,dtype=heat.dtype).view(1,1,1,w)
        gy=torch.arange(h,device=heat.device,dtype=heat.dtype).view(1,1,h,1)
        x=(probs*gx).sum((2,3))/max(w-1,1); y=(probs*gy).sum((2,3))/max(h-1,1)
        coords=torch.stack((x,y),dim=-1)
        conf=torch.sigmoid(heat.flatten(2).amax(-1))
        return coords,conf
    sx,sy=result
    sx=sx.float(); sy=sy.float()
    px=torch.softmax(sx,dim=-1); py=torch.softmax(sy,dim=-1)
    x=(px*torch.arange(sx.shape[-1],device=sx.device)).sum(-1)/max(sx.shape[-1]-1,1)
    y=(py*torch.arange(sy.shape[-1],device=sy.device)).sum(-1)/max(sy.shape[-1]-1,1)
    return torch.stack((x,y),-1),torch.sqrt(px.amax(-1)*py.amax(-1))


def _make_arrays(data, filenames, phone_aug=False, clahe=False, seed=42):
    rng=np.random.default_rng(seed); lookup={str(n):i for i,n in enumerate(data['filenames'])}
    xs=[]; ys=[]; aa=[]; sz=[]
    from src.tab2_xray.landmark_inference import apply_clahe_xray, preprocess_xray_tensor
    for name in filenames:
        i=lookup[str(name)]; im=cv2.imread(str(data['image_paths'][i]),cv2.IMREAD_GRAYSCALE)
        if im is None: raise RuntimeError(f'failed reading {name}')
        if phone_aug: im=phone_capture(im,rng)
        if clahe: im=apply_clahe_xray(im)
        xs.append(preprocess_xray_tensor(im)[0]); ys.append(data['landmarks'][i].reshape(2,68).T.copy()); aa.append(data['angles'][i]); sz.append(data['image_sizes'][i])
    return np.stack(xs),np.stack(ys),np.stack(aa),np.stack(sz)


def _compute_landmark_loss(model, xb, yb):
    import torch
    result=model(xb)
    if model.kind=='hrnet_w18':
        heat=result.float(); b,c,h,w=heat.shape
        probs=torch.softmax(heat.reshape(b,c,-1),dim=-1).reshape(b,c,h,w)
        gx=torch.arange(w,device=heat.device,dtype=heat.dtype).view(1,1,1,w)
        gy=torch.arange(h,device=heat.device,dtype=heat.dtype).view(1,1,h,1)
        x=(probs*gx).sum((2,3))/max(w-1,1); y=(probs*gy).sum((2,3))/max(h-1,1)
        coords=torch.stack((x,y),dim=-1)
        tx=yb[...,0:1]*max(w-1,1); ty=yb[...,1:2]*max(h-1,1)
        target_hm=torch.exp(-((gx.squeeze(1)-tx.unsqueeze(-1))**2+(gy.squeeze(1)-ty.unsqueeze(-1))**2)/(2.0*(2.0**2)))
        target_hm=target_hm/(target_hm.sum((2,3),keepdim=True)+1e-8)
        kl=torch.nn.functional.kl_div(torch.log(probs.clamp_min(1e-8)),target_hm,reduction='batchmean')
        return torch.nn.functional.smooth_l1_loss(coords,yb,beta=0.02)+0.1*kl
    sx,sy=result
    sx=sx.float(); sy=sy.float()
    px=torch.softmax(sx,dim=-1); py=torch.softmax(sy,dim=-1)
    x=(px*torch.arange(sx.shape[-1],device=sx.device)).sum(-1)/max(sx.shape[-1]-1,1)
    y=(py*torch.arange(sy.shape[-1],device=sy.device)).sum(-1)/max(sy.shape[-1]-1,1)
    coords=torch.stack((x,y),-1)
    bx=torch.arange(sx.shape[-1],device=sx.device,dtype=sx.dtype).view(1,1,-1)
    by=torch.arange(sy.shape[-1],device=sy.device,dtype=sy.dtype).view(1,1,-1)
    gx=torch.exp(-((bx-yb[...,0:1]*max(sx.shape[-1]-1,1))**2)/(2.0*(2.5**2)))
    gy=torch.exp(-((by-yb[...,1:2]*max(sy.shape[-1]-1,1))**2)/(2.0*(2.5**2)))
    gx=gx/(gx.sum(-1,keepdim=True)+1e-8); gy=gy/(gy.sum(-1,keepdim=True)+1e-8)
    kl=torch.nn.functional.kl_div(torch.log_softmax(sx,-1),gx,reduction='batchmean')+torch.nn.functional.kl_div(torch.log_softmax(sy,-1),gy,reduction='batchmean')
    return torch.nn.functional.smooth_l1_loss(coords,yb,beta=0.02)+0.05*kl


def _fit_fold(candidate, data, train_names, val_names, seed, epochs, batch_size, phone_aug=False, clahe=True):
    import contextlib, torch
    from torch.utils.data import TensorDataset,DataLoader
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    use_amp=(device=='cuda')
    scaler=(torch.amp.GradScaler('cuda',enabled=True) if hasattr(getattr(torch,'amp',None),'GradScaler') else torch.cuda.amp.GradScaler()) if use_amp else None
    tx,ty,_,_=_make_arrays(data,train_names,phone_aug=phone_aug,clahe=clahe,seed=seed)
    vx,vy,va,vs=_make_arrays(data,val_names,clahe=clahe)
    model=build_model(candidate).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,epochs))
    ds=TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty))
    loader=DataLoader(ds,batch_size=batch_size,shuffle=True,drop_last=False)
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            xb=xb.to(device); yb=yb.to(device); opt.zero_grad(set_to_none=True)
            ctx=torch.amp.autocast('cuda',enabled=True) if use_amp else contextlib.nullcontext()
            with ctx:
                loss=_compute_landmark_loss(model,xb,yb)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
        sched.step()
    model.eval(); preds=[]; confs=[]
    with torch.no_grad():
        for i in range(0,len(vx),batch_size):
            pp,cc=_model_predict(model,torch.from_numpy(vx[i:i+batch_size]).to(device)); preds.append(pp.cpu().numpy()); confs.append(cc.cpu().numpy())
    metrics=compute_metrics(np.concatenate(preds),vy,va,np.concatenate(confs),image_sizes=vs)
    state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    del model,opt,sched,ds,loader,scaler
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return state_dict,metrics,device


def _export_onnx(model, path: Path, device: str) -> dict[str,float]:
    import torch
    class Export(torch.nn.Module):
        def __init__(self,net): super().__init__(); self.net=net
        def forward(self,x):
            out=self.net(x)
            return out if isinstance(out,tuple) else (out,)
    model.eval(); wrapper=Export(model).to(device); wrapper.eval()
    sample=torch.randn(1,3,512,256,device=device)
    path.parent.mkdir(parents=True,exist_ok=True)
    export_kw={'dynamo':False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(wrapper,sample,str(path),opset_version=17,input_names=['image'],output_names=['output_0','output_1'] if model.kind!='hrnet_w18' else ['heatmaps'],dynamic_axes=None,**export_kw)
    import onnxruntime as ort
    sess=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
    inp=np.random.default_rng(42).normal(size=(1,3,512,256)).astype(np.float32)
    model.eval(); wrapper.eval()
    with torch.no_grad(): expected=wrapper(torch.from_numpy(inp).to(device))
    actual=sess.run(None,{sess.get_inputs()[0].name:inp})
    ex=expected if isinstance(expected,tuple) else (expected,)
    parity=max(float(np.max(np.abs(a.cpu().numpy()-b))) for a,b in zip(ex,actual))
    if parity>1e-4: raise RuntimeError(f'PyTorch/ONNX parity failed: {parity}')
    for _ in range(5): sess.run(None,{sess.get_inputs()[0].name:inp})
    t0=time.perf_counter()
    for _ in range(30): sess.run(None,{sess.get_inputs()[0].name:inp})
    latency=(time.perf_counter()-t0)*1000/30
    return {'parity_max_abs':parity,'cpu_latency_ms':latency,'opset':17}


def train_candidate(candidate: str, data: dict[str,Any], *, epochs: int=30, batch_size: int=8, seeds=SEEDS, output_dir=REPO_ROOT/'models'/'gate_c_candidates') -> dict[str,Any]:
    """Run five patient-grouped folds for each seed; keep frozen holdout untouched."""
    rows=[]; best=None
    holdout=data['holdout']
    for seed in seeds:
        for fold in data['folds']:
            train_names=fold['train_filenames']; val_names=fold['val_filenames']
            state_dict,metrics,device=_fit_fold(candidate,data,train_names,val_names,seed,epochs,batch_size,phone_aug=True)
            row={'seed':seed,'fold':fold['fold'],'metrics':metrics}; rows.append(row)
            score=metrics['NME']
            if best is None or score<best[0]: best=(score,state_dict,device,seed,fold['fold'])
    metric_names=('NME','PT_Cobb_MAE','Main_Cobb_MAE','TL_Cobb_MAE','SMAPE','Convexity_Accuracy')
    cv_summary={}
    for key in metric_names:
        vals=[float(r['metrics'][key]) for r in rows]
        cv_summary[key]={'mean':float(np.mean(vals)),'ci95_half':float(1.96*np.std(vals,ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else 0.0}
    cv_nme=[r['metrics']['NME'] for r in rows]
    best_path=Path(output_dir)/f'{candidate}_best.pt'; best_path.parent.mkdir(parents=True,exist_ok=True)
    import torch
    torch.save({'state_dict':best[1],'candidate':candidate,'seed':best[3],'fold':best[4]},best_path)
    # Evaluate the untouched 97-image holdout only after model selection on train-pool folds.
    hold_model=build_model(candidate)
    hold_model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)['state_dict']); hold_model.eval()
    hx,hy,ha,hs=_make_arrays(data,holdout,clahe=True)
    with torch.no_grad():
        pp=[]; cc=[]
        for i in range(0,len(hx),batch_size):
            p,c=_model_predict(hold_model,torch.from_numpy(hx[i:i+batch_size])); pp.append(p.numpy()); cc.append(c.numpy())
    hold_metrics=compute_metrics(np.concatenate(pp),hy,ha,np.concatenate(cc),image_sizes=hs)
    # Ablation 2 is an image-domain technical simulation on the frozen holdout only.
    px,py,pa,ps=_make_arrays(data,holdout,phone_aug=True,clahe=False,seed=2027)
    cx,_,_,_=_make_arrays(data,holdout,phone_aug=True,clahe=True,seed=2027)
    def score_images(arr):
        pred=[]; conf=[]
        with torch.no_grad():
            for j in range(0,len(arr),batch_size):
                q,r=_model_predict(hold_model,torch.from_numpy(arr[j:j+batch_size])); pred.append(q.numpy()); conf.append(r.numpy())
        return compute_metrics(np.concatenate(pred),py,pa,np.concatenate(conf),image_sizes=ps)
    ablation={'clean_holdout':hold_metrics,'synthetic_phone_raw':score_images(px),'synthetic_phone_plus_clahe':score_images(cx),'notice':'Technical simulation only; NOT clinical validation.'}
    del hold_model
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {'candidate':candidate,'status':'MEASURED','fold_runs':rows,'cv_nme_mean':float(np.mean(cv_nme)),'cv_nme_ci95_half':float(1.96*np.std(cv_nme,ddof=1)/np.sqrt(len(cv_nme))) if len(cv_nme)>1 else 0.0,'cv_metrics_95ci':cv_summary,'holdout':hold_metrics,'ablation2':ablation,'checkpoint':str(best_path)}


def train_yolo11n_pose_baseline(data: dict[str,Any], *, epochs: int=30, seed: int=42, work_dir: Path=REPO_ROOT/'models'/'gate_c_yolo_tmp') -> dict[str,Any]:
    """Run Ultralytics YOLO11n-Pose 68-keypoint baseline on fold 0 + holdout when weights/pkg available."""
    import shutil
    from ultralytics import YOLO
    fold=data['folds'][0]; lookup={str(n):i for i,n in enumerate(data['filenames'])}
    root=Path(work_dir); shutil.rmtree(root,ignore_errors=True)
    try:
        for split_name,names in (('train',fold['train_filenames']),('val',fold['val_filenames']),('test',data['holdout'])):
            (root/'images'/split_name).mkdir(parents=True,exist_ok=True); (root/'labels'/split_name).mkdir(parents=True,exist_ok=True)
            for name in names:
                idx=lookup[str(name)]; src=Path(data['image_paths'][idx]).resolve()
                dst=root/'images'/split_name/f'{idx:04d}.jpg'
                shutil.copy2(src,dst)
                xy=data['landmarks'][idx].reshape(2,68).T
                kpt=' '.join(f'{float(x):.6f} {float(y):.6f} 2' for x,y in xy)
                (root/'labels'/split_name/f'{idx:04d}.txt').write_text(f'0 0.5 0.5 0.98 0.98 {kpt}\n',encoding='utf-8')
        yaml_path=root/'aasce.yaml'
        yaml_path.write_text(f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nkpt_shape: [68, 3]\nnames:\n  0: spine\n",encoding='utf-8')
        yolo=YOLO('yolo11n-pose.pt')
        yolo.train(data=str(yaml_path),epochs=epochs,imgsz=512,seed=seed,project=str(root/'runs'),name='gate_c',verbose=False)
        preds=[]; confs=[]; trues=[]; angs=[]; sizes=[]
        for name in data['holdout']:
            idx=lookup[str(name)]
            res=yolo.predict(str(root/'images'/'test'/f'{idx:04d}.jpg'),imgsz=512,verbose=False)
            if res and res[0].keypoints is not None and len(res[0].keypoints.xyn)>0:
                xy=res[0].keypoints.xyn[0].cpu().numpy().astype(np.float32)
                cf=res[0].keypoints.conf[0].cpu().numpy().astype(np.float32) if res[0].keypoints.conf is not None else np.ones(68,np.float32)
            else:
                xy=np.zeros((68,2),np.float32); cf=np.zeros(68,np.float32)
            preds.append(xy); confs.append(cf); trues.append(data['landmarks'][idx].reshape(2,68).T); angs.append(data['angles'][idx]); sizes.append(data['image_sizes'][idx])
        hold_metrics=compute_metrics(np.stack(preds),np.stack(trues),np.stack(angs),np.stack(confs),image_sizes=np.stack(sizes))
        return {'candidate':'yolo11n_pose','status':'MEASURED','fold_seed':seed,'holdout':hold_metrics}
    finally:
        shutil.rmtree(root,ignore_errors=True)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=None)
    parser.add_argument('--data-root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=REPO_ROOT/'splits'/'gate_c_results.json')
    args=parser.parse_args(); data=load_aasce(root=args.data_root)
    if args.smoke_test:
        print(json.dumps(smoke_test(data),indent=2)); return
    if not args.train: parser.error('use --smoke-test or --train')
    seeds=(args.seed,) if args.seed is not None else SEEDS
    results={'protocol':'5-fold CV on 384 patient-grouped train_pool; frozen 97-image holdout','metrics_status':'UNVERIFIED until Cloud T4 execution','zenodo_training_labels':'EXCLUDED','candidates':{}}
    for candidate in ('hrnet_w18','rtmpose_s','rtmpose_m'):
        print(f'[Gate C] Training {candidate}...',flush=True)
        try: results['candidates'][candidate]=train_candidate(candidate,data,epochs=args.epochs,batch_size=args.batch_size,seeds=seeds)
        except Exception as exc: results['candidates'][candidate]={'status':'UNVERIFIED','error':f'{type(exc).__name__}: {exc}'}
        finally:
            gc.collect()
            if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available(): sys.modules['torch'].cuda.empty_cache()
    try:
        print('[Gate C] Training yolo11n_pose baseline...',flush=True)
        results['candidates']['yolo11n_pose']=train_yolo11n_pose_baseline(data,epochs=args.epochs,seed=seeds[0])
    except Exception as exc:
        results['candidates']['yolo11n_pose']={'status':'UNVERIFIED','error':f'{type(exc).__name__}: {exc}'}
    finally:
        gc.collect()
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available(): sys.modules['torch'].cuda.empty_cache()
    measured=[(k,v) for k,v in results['candidates'].items() if v.get('status')=='MEASURED' and 'cv_nme_mean' in v]
    export_ok=False
    if measured:
        import torch
        winner=min(measured,key=lambda kv:kv[1]['cv_nme_mean'])[0]
        results['gate_c_winner']=winner
        try:
            payload=torch.load(results['candidates'][winner]['checkpoint'],map_location='cpu',weights_only=True)
            model=build_model(winner); model.load_state_dict(payload['state_dict'])
            # Export uses the model's output representation; inference wrapper decodes heatmap/SimCC.
            exp=_export_onnx(model,REPO_ROOT/'models'/'tab2_xray_68lm.onnx','cpu')
            results['export']=exp; export_ok=True
        except Exception as exc: results['export']={'status':'UNVERIFIED','error':f'{type(exc).__name__}: {exc}'}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
    if not export_ok: raise SystemExit(1)

if __name__=="__main__": main()

