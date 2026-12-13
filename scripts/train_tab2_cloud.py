"""Cloud T4 Gate C training and evaluation for AASCE 68-landmark detection.

All benchmark results remain UNVERIFIED until executed on the frozen protocol.
Zenodo curated labels are intentionally excluded from every training/evaluation path.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, inspect, json, os, random, statistics, time, sys, traceback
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
CANDIDATES=("hrnet_w18","rtmpose_s","rtmpose_m")
RTMPOSE_VERSION="1.3.2"


def load_aasce(root: Path=ROOT, split_path: Path=SPLIT_PATH) -> dict[str,Any]:
    root=Path(root); txt=root/"train_txt"
    names=np.loadtxt(txt/"filenames.csv",delimiter=",",dtype=str,ndmin=1).reshape(-1)
    landmarks=np.loadtxt(txt/"landmarks.csv",delimiter=",",dtype=np.float32,ndmin=2)
    angles=np.loadtxt(txt/"angles.csv",delimiter=",",dtype=np.float32,ndmin=2)
    if len(names)!=481 or landmarks.shape!=(481,136) or angles.shape!=(481,3):
        raise ValueError(f"expected 481 filenames, (481,136) landmarks and (481,3) angles; got {len(names)}, {landmarks.shape}, {angles.shape}")
    if not np.isfinite(landmarks).all() or not np.isfinite(angles).all():
        raise ValueError("Nonfinite AASCE labels")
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
    validate_split(names.tolist(), train_pool, holdout, folds)
    curated=root/"curated_zenodo_4413665"
    if any(curated.as_posix() in p.as_posix() for p in image_paths): raise AssertionError("Zenodo labels must not enter training paths")
    sizes=[]
    for p in image_paths:
        im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        if im is None: raise RuntimeError(f"failed reading image size: {p}")
        sizes.append((im.shape[1],im.shape[0]))
    return {"root":root,"filenames":names,"image_paths":image_paths,"image_sizes":np.asarray(sizes,dtype=np.int32),"landmarks":landmarks,"angles":angles,"split":split,"train_pool":train_pool,"holdout":holdout,"folds":folds,"training_paths":[p for n,p in zip(names,image_paths) if n not in set(holdout)]}


def patient_group(name):
    # Same frozen grouping rule as eda_audit_all.py: remove scan/view suffix.
    import re
    stem=Path(str(name)).stem
    match=re.match(r"^(sunhl-\d+th-\d+-[A-Za-z]+-\d+-\d+)\b",stem)
    return match.group(1) if match else stem.split(" ")[0]


def validate_split(names, train_pool, holdout, folds):
    if len(set(names)) != len(names) or set(train_pool) & set(holdout) or set(train_pool)|set(holdout) != set(names):
        raise ValueError("Invalid or overlapping AASCE partition")
    if {patient_group(n) for n in train_pool} & {patient_group(n) for n in holdout}:
        raise ValueError("Patient overlap between train pool and holdout")
    seen=[]
    for fold in folds:
        tr,va=fold['train_filenames'],fold['val_filenames']
        if len(set(tr))!=len(tr) or len(set(va))!=len(va) or set(tr)&set(va) or set(tr)|set(va)!=set(train_pool):
            raise ValueError("Invalid fold partition")
        if {patient_group(n) for n in tr} & {patient_group(n) for n in va}:
            raise ValueError("Patient overlap in CV fold")
        seen.extend(va)
    if len(folds)!=5 or len(seen)!=len(train_pool) or set(seen)!=set(train_pool):
        raise ValueError("CV validation must cover train pool exactly once")


def compute_metrics(pred_xy: np.ndarray, true_xy: np.ndarray, angles_true: np.ndarray, confidences: np.ndarray | None=None, image_sizes: np.ndarray | None=None) -> dict[str,Any]:
    from src.tab2_xray.cobb_solver import compute_cobb_output
    p=np.clip(np.asarray(pred_xy,dtype=np.float32),0,1); t=np.clip(np.asarray(true_xy,dtype=np.float32),0,1)
    scale=np.asarray(image_sizes,dtype=np.float32)[:,None,:] if image_sizes is not None else np.array([256,512],np.float32)[None,None,:]
    tp=t*scale
    diagonal=np.linalg.norm(tp.max(axis=1)-tp.min(axis=1),axis=-1).clip(1e-6)
    per_image_nme=np.linalg.norm((p-t)*scale,axis=-1).mean(axis=1)/diagonal
    nme=float(per_image_nme.mean())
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
    smape=float(np.mean(np.abs(pa-ta)/(np.abs(pa)+np.abs(ta)+1e-6))*100)
    conv_acc=float(np.mean([a==b for a,b in zip(pred_conv,true_conv)]))
    out={"NME":nme,"Main_Cobb_MAE":float(mae[0]),"PT_Cobb_MAE":float(mae[1]),"TL_Cobb_MAE":float(mae[2]),"SMAPE":smape,"Convexity_Accuracy":conv_acc}
    if confidences is not None: out["risk_coverage"]=risk_coverage(np.asarray(confidences),per_image_nme)
    return out


def risk_coverage(conf: np.ndarray, errors: np.ndarray) -> list[dict[str,float]]:
    order=np.argsort(-np.asarray(conf).reshape(len(conf),-1).mean(1)); out=[]
    for tau in (.5,.6,.7,.8,.9,1.0):
        n=max(1,int(np.ceil(tau*len(order)))); ids=order[:n]
        out.append({"coverage":float(n/len(order)),"mean_nme":float(np.mean(errors[ids])),"confidence_threshold":float(np.min(np.asarray(conf).reshape(len(conf),-1).mean(1)[ids]))})
    return out


def _build_official_rtmpose(candidate, pretrained):
    import mmpose
    import torch
    from mmengine.config import Config
    from mmpose.registry import MODELS
    from mmpose.utils import register_all_modules

    if mmpose.__version__ != RTMPOSE_VERSION:
        raise RuntimeError(f"Gate C requires MMPose {RTMPOSE_VERSION}")
    register_all_modules()
    variant = candidate[-1]
    filename = f"rtmpose-{variant}_8xb256-420e_coco-256x192.py"
    folder = "configs/body_2d_keypoint/rtmpose/coco"
    config_path = Path(mmpose.__file__).parent / ".mim" / folder / filename
    cfg = Config.fromfile(config_path)
    pretrained_url = cfg.model.backbone.init_cfg.checkpoint if pretrained else None
    if not pretrained:
        cfg.model.backbone.init_cfg = None
    cfg.model.head.out_channels = 68
    network = MODELS.build(cfg.model)
    network.init_weights()
    width, height = cfg.codec.input_size

    class OfficialRTMPose(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.estimator = network
            self.kind = candidate
            self.architecture = f"OpenMMLab RTMPose-{variant} CSPNeXt + RTMCCHead (68 landmarks)"
            self.input_size = (width, height)
            self.config_source = f"https://github.com/open-mmlab/mmpose/blob/v{RTMPOSE_VERSION}/{folder}/{filename}"
            self.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
            self.pretrained_source = pretrained_url

        def forward(self, x):
            # Use the upstream head raster within the shared Tab 2 interface.
            x = torch.nn.functional.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
            return self.estimator.head(self.estimator.extract_feat(x))

    return OfficialRTMPose()


def build_model(candidate: str="rtmpose_s", *, pretrained=True):
    from torch import nn
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate: {candidate}")
    if candidate != "hrnet_w18":
        return _build_official_rtmpose(candidate, pretrained)

    class HRNet(nn.Module):
        def __init__(self):
            super().__init__()
            import timm
            self.kind = candidate
            self.backbone = timm.create_model("hrnet_w18", pretrained=pretrained, features_only=True)
            self.proj = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in self.backbone.feature_info.channels()])
            self.architecture = "timm HRNet-W18 features + heatmap fusion head"
            self.pretrained_source = "timm hrnet_w18 default weights" if pretrained else None
            self.heat = nn.Conv2d(96, 68, 1)

        def forward(self, x):
            feats = self.backbone(x)
            size = feats[0].shape[-2:]
            fused = sum(nn.functional.interpolate(proj(feat), size=size, mode="bilinear", align_corners=False)
                        for proj, feat in zip(self.proj, feats)) / len(feats)
            return self.heat(fused)

    return HRNet()


def phone_capture(image: np.ndarray, rng: np.random.Generator, *, landmarks=None):
    h,w=image.shape[:2]; angle=float(rng.uniform(-15,15)); mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1.0)
    transformed=None
    if landmarks is not None:
        xy=np.asarray(landmarks,dtype=np.float32).reshape(68,2)
        pixel=xy*np.array([w,h],np.float32)
        transformed=(pixel @ mat[:,:2].T + mat[:,2])/np.array([w,h])
        # Reject rotations cropping a labeled corner; do not invent edge labels.
        if np.any((transformed<0)|(transformed>1)):
            mat=np.array([[1.,0.,0.],[0.,1.,0.]])
            transformed=xy.copy()
    out=cv2.warpAffine(image,mat,(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    if rng.random()<.7:
        overlay=np.zeros_like(out); cv2.ellipse(overlay,(int(w*rng.uniform(.2,.8)),int(h*rng.uniform(.2,.8))),(int(w*.15),int(h*.08)),float(rng.uniform(0,180)),0,360,255,-1); out=cv2.addWeighted(out,1.0,overlay,.18,0)
    noise=rng.normal(0,6,out.shape)
    out=np.clip(out.astype(np.float32)+noise,0,255).astype(np.uint8)
    return (out,transformed.astype(np.float32)) if landmarks is not None else out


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
    sx, sy = (logits.float() for logits in result)
    raw_score = torch.minimum(sx.amax(-1), sy.amax(-1))
    x = sx.argmax(-1).float() / sx.shape[-1]
    y = sy.argmax(-1).float() / sy.shape[-1]
    xy = torch.stack((x, y), dim=-1)
    # SimCCLabel marks a nonpositive peak missing. Keep the public range [0, 1].
    xy = torch.where(raw_score[..., None] > 0, xy, torch.zeros_like(xy))
    return xy, raw_score.clamp(0, 1)


def _make_arrays(data, filenames, phone_aug=False, clahe=False, seed=42):
    rng=np.random.default_rng(seed); lookup={str(n):i for i,n in enumerate(data['filenames'])}
    xs=[]; ys=[]; aa=[]; sz=[]
    from src.tab2_xray.landmark_inference import apply_clahe_xray, preprocess_xray_tensor
    for name in filenames:
        i=lookup[str(name)]; im=cv2.imread(str(data['image_paths'][i]),cv2.IMREAD_GRAYSCALE)
        if im is None: raise RuntimeError(f'failed reading {name}')
        xy=data['landmarks'][i].reshape(2,68).T.copy()
        angles=data['angles'][i]
        if phone_aug:
            im,xy=phone_capture(im,rng,landmarks=xy)
            from src.tab2_xray.cobb_solver import compute_cobb_output
            ca=compute_cobb_output(xy,width=im.shape[1],height=im.shape[0])["cobb_angles_deg"]
            angles=[ca["main_thoracic"],ca["proximal_thoracic"],ca["thoracolumbar_lumbar"]]
        if clahe: im=apply_clahe_xray(im)
        xs.append(preprocess_xray_tensor(im)[0]); ys.append(xy); aa.append(angles); sz.append(data['image_sizes'][i])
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
    head = model.estimator.head
    codec = head.decoder
    dims = np.asarray(model.input_size, dtype=np.float32)
    # A normalized coordinate of 1 reaches one bin beyond the SimCC axis.
    target = np.clip(yb.detach().cpu().numpy() * dims, 0, dims - 1 / codec.simcc_split_ratio)
    encoded = [codec.encode(points[None]) for points in target]
    labels = [
        xb.new_tensor(np.concatenate([sample[key] for sample in encoded]), dtype=torch.float32)
        for key in ("keypoint_x_labels", "keypoint_y_labels", "keypoint_weights")
    ]
    sx, sy = (logits.float() for logits in result)
    return head.loss_module((sx, sy), tuple(labels[:2]), labels[2])


def _fit_fold(candidate, data, train_names, val_names, seed, epochs, batch_size, phone_aug=False, clahe=True):
    import contextlib, torch
    from torch.utils.data import TensorDataset,DataLoader
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    use_amp=(device=='cuda')
    scaler=(torch.amp.GradScaler('cuda',enabled=True) if hasattr(getattr(torch,'amp',None),'GradScaler') else torch.cuda.amp.GradScaler()) if use_amp else None
    tx,ty,_,_=_make_arrays(data,train_names,phone_aug=phone_aug,clahe=clahe,seed=seed)
    if val_names: vx,vy,va,vs=_make_arrays(data,val_names,clahe=clahe)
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
        print(f'[{candidate}] seed={seed} epoch={epoch+1}/{epochs} loss={float(loss.detach()):.6f}',flush=True)
    model.eval(); preds=[]; confs=[]
    metrics={}
    if val_names:
        with torch.no_grad():
            for i in range(0,len(vx),batch_size):
                pp,cc=_model_predict(model,torch.from_numpy(vx[i:i+batch_size]).to(device)); preds.append(pp.cpu().numpy()); confs.append(cc.cpu().numpy())
        metrics=compute_metrics(np.concatenate(preds),vy,va,np.concatenate(confs),image_sizes=vs)
    state_dict = {} if val_names else {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    provenance = {'architecture': model.architecture, 'pretrained_source': model.pretrained_source}
    if candidate != "hrnet_w18":
        provenance.update(config_source=model.config_source, config_sha256=model.config_sha256)
    del model,opt,sched,ds,loader,scaler
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return state_dict,metrics,provenance


def _export_onnx(model, path: Path, device: str, *, sample_input=None) -> dict[str,float]:
    import torch
    class Export(torch.nn.Module):
        def __init__(self,net): super().__init__(); self.net=net
        def forward(self,x):
            return _model_predict(self.net,x)
    model=model.to(device).float().eval(); wrapper=Export(model).to(device).eval()
    if sample_input is None:
        sample_input = np.random.default_rng(42).normal(size=(1,3,512,256)).astype(np.float32)
    sample = torch.from_numpy(sample_input).to(device)
    path.parent.mkdir(parents=True,exist_ok=True)
    export_kw={'dynamo':False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(wrapper,sample,str(path),opset_version=17,input_names=['image'],output_names=['landmarks_norm','confidences'],dynamic_axes=None,**export_kw)
    model.eval(); wrapper.eval()
    import onnxruntime as ort
    options=ort.SessionOptions(); options.intra_op_num_threads=4; options.inter_op_num_threads=1
    sess=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    with torch.no_grad():
        expected = tuple(value.cpu().numpy() for value in wrapper(sample))
    actual = sess.run(["landmarks_norm", "confidences"], {"image": sample_input})
    shapes = [(1, 68, 2), (1, 68)]
    if any([value.shape for value in outputs] != shapes for outputs in (expected, actual)):
        raise RuntimeError("ONNX export must return landmarks [1,68,2] and confidences [1,68]")
    if any(not np.isfinite(value).all() for outputs in (expected, actual) for value in outputs):
        raise RuntimeError("Nonfinite PyTorch or ONNX export output")
    parity=max(float(np.max(np.abs(a-b))) for a,b in zip(expected,actual))
    if not np.isfinite(parity) or parity>1e-4: raise RuntimeError(f'PyTorch/ONNX parity failed: {parity}')
    for _ in range(5): sess.run(None,{"image":sample_input})
    t0=time.perf_counter()
    for _ in range(30): sess.run(None,{"image":sample_input})
    latency=(time.perf_counter()-t0)*1000/30
    return {'parity_max_abs':parity,'cpu_latency_ms':latency,'opset':17,'outputs':'normalized coordinates + confidence; decoder embedded','raw_logit_parity':'UNVERIFIED; not deployed outputs'}


def train_candidate(candidate: str, data: dict[str,Any], *, epochs: int=30, batch_size: int=8, seeds=SEEDS, output_dir=REPO_ROOT/'models'/'gate_c_candidates') -> dict[str,Any]:
    """Run five patient-grouped folds for each seed; keep frozen holdout untouched."""
    rows=[]
    holdout=data['holdout']
    for seed in seeds:
        for fold in data['folds']:
            train_names=fold['train_filenames']; val_names=fold['val_filenames']
            _,metrics,_=_fit_fold(candidate,data,train_names,val_names,seed,epochs,batch_size,phone_aug=True)
            row={'seed':seed,'fold':fold['fold'],'metrics':metrics}; rows.append(row)
    metric_names=('NME','PT_Cobb_MAE','Main_Cobb_MAE','TL_Cobb_MAE','SMAPE','Convexity_Accuracy')
    seed_means = {
        seed: {key: statistics.mean(row['metrics'][key] for row in rows if row['seed'] == seed)
               for key in metric_names}
        for seed in seeds
    }
    cv_summary = {
        key: {
            'mean': statistics.mean(metrics[key] for metrics in seed_means.values()),
            'seed_sd': statistics.stdev(metrics[key] for metrics in seed_means.values()) if len(seeds) > 1 else None,
        }
        for key in metric_names
    }
    cv_nme=[r['metrics']['NME'] for r in rows]
    best_path=Path(output_dir)/f'{candidate}_best.pt'; best_path.parent.mkdir(parents=True,exist_ok=True)
    import torch
    # Select seed using CV only, then refit on all 384 train-pool images.
    selected_seed=min(seeds,key=lambda seed:np.mean([np.mean([r['metrics'][k] for k in ('Main_Cobb_MAE','PT_Cobb_MAE','TL_Cobb_MAE')]) for r in rows if r['seed']==seed]))
    final_state,_,provenance = _fit_fold(candidate,data,data['train_pool'],[],selected_seed,epochs,batch_size,phone_aug=True)
    torch.save({'state_dict':final_state,'candidate':candidate,'seed':selected_seed,
                'refit_images':len(data['train_pool']), **provenance},best_path)
    del final_state
    # Evaluate the untouched 97-image holdout only after model selection on train-pool folds.
    hold_model=build_model(candidate,pretrained=False)
    hold_model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)['state_dict'], strict=True)
    hold_model.eval()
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
    return {
        'candidate': candidate, **provenance, 'status': 'MEASURED', 'fold_runs': rows,
        'cv_cobb_mae_mean': float(np.mean([np.mean([r['metrics'][k] for k in ('Main_Cobb_MAE','PT_Cobb_MAE','TL_Cobb_MAE')]) for r in rows])),
        'selected_seed': selected_seed, 'refit_images': len(data['train_pool']),
        'cv_nme_mean': float(np.mean(cv_nme)), 'cv_metrics_by_seed': seed_means,
        'cv_metrics_mean_and_seed_sd': cv_summary,
        'holdout': hold_metrics, 'ablation2': ablation, 'checkpoint': str(best_path),
    }


def train_yolo11n_pose_baseline(data: dict[str,Any], *, epochs: int=30, seed: int=42, work_dir: Path=REPO_ROOT/'models'/'gate_c_yolo_tmp') -> dict[str,Any]:
    """Run Ultralytics YOLO11n-Pose 68-keypoint baseline on fold 0 + holdout when weights/pkg available."""
    import shutil
    root=Path(work_dir).resolve()
    allowed=(REPO_ROOT/'models').resolve()
    if root==allowed or not root.is_relative_to(allowed):
        raise ValueError('YOLO temporary directory must be a child of repository models/')
    from ultralytics import YOLO
    fold=data['folds'][0]; lookup={str(n):i for i,n in enumerate(data['filenames'])}
    shutil.rmtree(root,ignore_errors=True)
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


def select_gate_c_winner(candidates):
    """CV Cobb MAE decides; holdout is never an input to selection."""
    best=min(candidates,key=lambda k:candidates[k]['cv_cobb_mae_mean'])
    if 'hrnet_w18' not in candidates: return best
    base=candidates['hrnet_w18']
    delta=base['cv_cobb_mae_mean']-candidates[best]['cv_cobb_mae_mean']
    return best if delta>=1.0 else 'hrnet_w18'


def preflight_models(data, output_dir):
    """Real architecture/loss/export checks before any full CV training."""
    import torch
    torch.set_num_threads(4)
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    results={}
    x,y,_,_=_make_arrays(data,data['train_pool'][:2],phone_aug=True,clahe=True)
    for candidate in CANDIDATES:
        torch.manual_seed(42)
        model=build_model(candidate,pretrained=False)
        loss=_compute_landmark_loss(model,torch.from_numpy(x),torch.from_numpy(y))
        if not torch.isfinite(loss): raise ValueError(f'Nonfinite loss: {candidate}')
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError(f'Nonfinite gradients: {candidate}')
        probe=_export_onnx(model,output_dir/f'{candidate}_probe.onnx','cpu')
        results[candidate]={'architecture':model.architecture,'parameters':sum(p.numel() for p in model.parameters()),
                            'finite_loss':float(loss.detach()),'export_probe':probe,'status':'VERIFIED_LOCAL_PREFLIGHT'}
        if candidate != 'hrnet_w18':
            results[candidate].update(config_source=model.config_source, config_sha256=model.config_sha256)
        print(json.dumps({candidate:results[candidate]}),flush=True)
        del model; gc.collect()
    return results


def training_memory_probe(data, *, batch_size=8, device="cuda", candidates=CANDIDATES, output_path=None, check_onnx=False):
    """Two optimizer steps expose Adam state/activation memory before the full sweep."""
    import contextlib
    from tempfile import TemporaryDirectory
    import torch
    if batch_size<1: raise ValueError("batch_size must be positive")
    if device not in ("cuda","cpu"):raise ValueError("probe device must be cuda or cpu")
    use_cuda=device=="cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: GPU memory cannot be verified on CPU")
    if check_onnx:
        torch.set_num_threads(4)
    x,y,_,_=_make_arrays(data,data['train_pool'][:batch_size],phone_aug=True,clahe=True)
    if len(x)!=batch_size:raise ValueError("Not enough training images for requested probe batch")
    report={'status':'RUNNING','device':device,'batch_size':batch_size,'optimizer':'AdamW','optimizer_steps':2,
            'scope':'short training-memory probe, not full CV or accuracy acceptance','candidates':{}}
    def persist():
        if output_path:
            target=Path(output_path);target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    for kind in candidates:
        model=opt=scaler=xb=yb=loss=None
        stage = "optimizer"
        row = {}
        try:
            print(f"[NB3 probe] {kind}: two optimizer steps on {device}, batch {batch_size}", flush=True)
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
            torch.manual_seed(42)
            model=build_model(kind,pretrained=False).to(device).train()
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            if use_cuda:
                scaler=torch.amp.GradScaler('cuda') if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler()
            xb=torch.from_numpy(x).to(device);yb=torch.from_numpy(y).to(device)
            losses=[];attempts=0;completed=0
            while completed<2 and attempts<10:
                attempts+=1
                opt.zero_grad(set_to_none=True)
                ctx=torch.amp.autocast('cuda') if use_cuda else contextlib.nullcontext()
                with ctx:loss=_compute_landmark_loss(model,xb,yb)
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {kind}')
                if scaler:
                    scaler.scale(loss).backward()
                    previous_scale=scaler.get_scale()
                    scaler.step(opt);scaler.update()
                    # AMP can skip overflowing warmup steps while adapting its scale.
                    if scaler.get_scale()<previous_scale:continue
                else:
                    loss.backward()
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                        raise RuntimeError(f'Nonfinite gradients: {kind}')
                    opt.step()
                completed+=1;losses.append(float(loss.detach()))
            if completed!=2:raise RuntimeError('AMP did not complete two finite optimizer steps within ten attempts')
            if not opt.state:raise RuntimeError('Optimizer state not allocated')
            if use_cuda:torch.cuda.synchronize(device)
            row = {
                'architecture':model.architecture,'losses':losses,'amp':use_cuda,'successful_optimizer_steps':completed,'attempts':attempts,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if use_cuda else None,
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if use_cuda else None,
                'total_device_bytes':torch.cuda.get_device_properties(device).total_memory if use_cuda else None,
                'device_name':torch.cuda.get_device_name(device) if use_cuda else 'CPU'}
            if check_onnx:
                stage = "onnx_export"
                print(f"[NB3 probe] {kind}: CPU ONNX export and parity", flush=True)
                model.zero_grad(set_to_none=True)
                opt=scaler=xb=yb=loss=None
                with TemporaryDirectory(prefix="nb3_onnx_probe_") as probe_dir:
                    row["export_probe"] = _export_onnx(
                        model, Path(probe_dir) / f"{kind}.onnx", "cpu", sample_input=x[:1]
                    )
            row["status"] = "VERIFIED_GPU_TWO_STEP_PROBE" if use_cuda else "VERIFIED_CPU_PROBE_ONLY"
            report['candidates'][kind] = row
        except Exception as exc:
            report['status']='FAIL'
            report['candidates'][kind] = {**row, 'status': 'FAIL', 'stage': stage, 'error': f'{type(exc).__name__}: {exc}'}
            persist();raise
        finally:
            del model,opt,scaler,xb,yb,loss
            gc.collect()
            if use_cuda:torch.cuda.empty_cache()
            persist()
    report['status']='VERIFIED_GPU_TWO_STEP_PROBE' if use_cuda else 'VERIFIED_CPU_PROBE_ONLY'
    persist()
    return report


def recover_export(checkpoint,output_path):
    """Recover a compatible trained checkpoint without rerunning expensive CV."""
    import torch
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    candidate=payload['candidate']
    model=build_model(candidate,pretrained=False)
    # Strict loading: incompatible legacy heads require retraining, never silent remapping.
    model.load_state_dict(payload['state_dict'],strict=True)
    probe=_export_onnx(model,Path(output_path),'cpu')
    return {'status':'VERIFIED_EXPORT_RECOVERY','candidate':candidate,'architecture':model.architecture,
            'checkpoint':str(checkpoint),'export':probe,'full_gate_c':'UNVERIFIED; recovery does not establish CV or deployment acceptance'}


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-preflight',action='store_true')
    parser.add_argument('--export-checkpoint',type=Path)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=None)
    parser.add_argument('--data-root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=REPO_ROOT/'splits'/'gate_c_results.json')
    args=parser.parse_args()
    if args.export_checkpoint:
        recovery=recover_export(args.export_checkpoint,REPO_ROOT/'models'/'tab2_xray_68lm.onnx')
        path=args.output.with_name('gate_c_export_recovery.json')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(recovery,indent=2),encoding='utf-8')
        print(json.dumps(recovery,indent=2));return
    data=load_aasce(root=args.data_root)
    if args.smoke_test:
        print(json.dumps(smoke_test(data),indent=2)); return
    if args.gpu_preflight:
        report = training_memory_probe(
            data, batch_size=args.batch_size, check_onnx=True,
            output_path=args.output.with_name('gate_c_gpu_preflight.json'),
        )
        print(json.dumps(report, indent=2))
        return
    if args.preflight:
        output_dir = args.output.parent if args.output != parser.get_default("output") else REPO_ROOT / ".pytest_cache"
        report = preflight_models(data, output_dir / "tab2_preflight")
        print(json.dumps(report, indent=2))
        if args.output != parser.get_default("output"):
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return
    if not args.train: parser.error('use --smoke-test, --preflight or --train')
    seeds=(args.seed,) if args.seed is not None else SEEDS
    results = {
        'protocol': '5-fold CV on 384 patient-grouped train_pool; frozen 97-image holdout',
        'split_sha256': hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        'epochs': args.epochs, 'batch_size': args.batch_size, 'seeds': list(seeds),
        'zenodo_training_labels': 'EXCLUDED', 'candidates': {},
        'gate_c_winner': None, 'laptop_latency_status': 'UNVERIFIED',
    }
    for candidate in CANDIDATES:
        print(f'[Gate C] Training {candidate}...',flush=True)
        try: results['candidates'][candidate]=train_candidate(candidate,data,epochs=args.epochs,batch_size=args.batch_size,seeds=seeds)
        except Exception as exc:
            traceback.print_exc()
            results['candidates'][candidate]={'status':'FAIL','error':f'{type(exc).__name__}: {exc}'}
        finally:
            gc.collect()
            if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available(): sys.modules['torch'].cuda.empty_cache()
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
    try:
        print('[Gate C] Training yolo11n_pose baseline...',flush=True)
        baseline_runs = [train_yolo11n_pose_baseline(data, epochs=args.epochs, seed=seed) for seed in seeds]
        results['candidates']['yolo11n_pose'] = {
            'status': 'MEASURED', 'scope': 'Fold 0 fit and validation, 97-image holdout reference',
            'runs': baseline_runs,
        }
    except Exception as exc:
        results['candidates']['yolo11n_pose']={'status':'FAIL','error':f'{type(exc).__name__}: {exc}'}
    finally:
        gc.collect()
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available(): sys.modules['torch'].cuda.empty_cache()
    measured = {name: row for name, row in results['candidates'].items()
                if name in CANDIDATES and row.get('status') == 'MEASURED'}
    baseline = results['candidates']['yolo11n_pose']
    results['architecture_protocol_complete'] = (
        tuple(seeds) == SEEDS and set(measured) == set(CANDIDATES)
        and all(len(row['fold_runs']) == 15 and row['refit_images'] == 384 for row in measured.values())
        and baseline['status'] == 'MEASURED'
    )
    results['architecture_notice'] = 'Official MMPose RTMPose-s/m adapted to 68 points. Laptop acceptance pending.'
    results['candidate_exports'] = {}
    if measured:
        import shutil
        import torch
        selected = select_gate_c_winner(measured)
        results['selected_candidate'] = selected
        for name, row in measured.items():
            path = Path(row['checkpoint']).with_name(f'{name}.onnx')
            model = payload = None
            try:
                payload = torch.load(row['checkpoint'], map_location='cpu', weights_only=True)
                model = build_model(name, pretrained=False)
                model.load_state_dict(payload['state_dict'], strict=True)
                export = _export_onnx(model, path, 'cpu')
                results['candidate_exports'][name] = {'status': 'EXPORTED', 'path': str(path), **export}
                if name == selected:
                    shutil.copyfile(path, REPO_ROOT/'models'/'tab2_xray_68lm.onnx')
                    results['export'] = export
            except Exception as exc:
                results['candidate_exports'][name] = {'status': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'}
            finally:
                del model, payload
                gc.collect()
    export_ok = 'export' in results
    results['status'] = 'PARTIAL_EXPORTED' if export_ok else 'FAIL'
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))
    if not export_ok: raise SystemExit(1)

if __name__=="__main__":
    # A CLI worker can inherit the notebook's inline backend from Kaggle.
    # Select a backend available inside the isolated training environment.
    os.environ["MPLBACKEND"] = "Agg"
    main()

