from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

from src.tab2_xray import XRayLandmarkOnnx, analyze_xray, preprocess_xray_tensor


def _full_points():
    xy=np.zeros((68,2),np.float32)
    for i in range(17):
        y=.04+i*.055
        xy[i*4:(i+1)*4]=[[.44,y],[.56,y],[.44,y+.012],[.56,y+.012]]
    return xy

class _Session:
    def __init__(self, outputs): self.outputs=outputs
    def get_inputs(self): return [type("I",(),{"name":"image"})()]
    def get_outputs(self): return [type("O",(),{"name":f"o{i}"})() for i in range(len(self.outputs))]
    def run(self,names,feed): return self.outputs


def test_real_aasce_clamping_and_split_audit():
    from scripts.train_tab2_cloud import load_aasce, smoke_test
    data=load_aasce()
    row=int(np.where(data["filenames"]=="sunhl-1th-25-Jul-2016-49 A AP.jpg")[0][0])
    assert np.max(data["landmarks"][row,68:])<=1.0
    assert np.max(data["landmarks"][row,68:])==1.0
    assert len(data["train_pool"])==384 and len(data["holdout"])==97
    assert data["image_sizes"].shape==(481,2)
    assert data["split"]["patient_overlap_holdout_vs_train"]==0
    assert all("curated_zenodo_4413665" not in p.as_posix() for p in data["training_paths"])
    assert smoke_test(data)["status"]=="PASS"
    from scripts.train_tab2_cloud import compute_metrics
    xy_gt=data["landmarks"][:5].reshape(5,2,68).transpose(0,2,1)
    perfect=compute_metrics(xy_gt,xy_gt,data["angles"][:5],image_sizes=data["image_sizes"][:5])
    assert perfect["Main_Cobb_MAE"]<0.1 and perfect["Convexity_Accuracy"]==1.0


def test_preprocess_shape_and_float32():
    tensor=preprocess_xray_tensor(np.arange(256*512,dtype=np.uint8).reshape(512,256))
    assert tensor.shape==(1,3,512,256) and tensor.dtype==np.float32

@pytest.mark.parametrize("mode",["direct","heatmap","simcc"])
def test_mock_outputs_and_exact_schema(mode):
    xy=_full_points(); conf=np.full((1,68),.95,np.float32)
    if mode=="direct": outputs=[xy[None],conf]
    elif mode=="heatmap":
        hm=np.zeros((1,68,32,16),np.float32)
        for i,(x,y) in enumerate(xy): hm[0,i,int(y*31),int(x*15)]=10
        outputs=[hm]
    else:
        sx=np.zeros((1,68,256),np.float32); sy=np.zeros((1,68,256),np.float32)
        for i,(x,y) in enumerate(xy): sx[0,i,int(x*255)]=10; sy[0,i,int(y*255)]=10
        outputs=[sx,sy]
    model=XRayLandmarkOnnx(session=_Session(outputs))
    image=np.indices((512,256)).sum(axis=0).astype(np.uint8)
    result=analyze_xray(image,model=model,apply_pii_redaction=False)
    expected={"schema","model","pii_redaction_applied","redacted_regions_count","film_scope_status","detected_vertebrae_count","landmarks_68_present","cobb_angles_deg","convexity_direction","csvl_apex_offset_norm","convexity_arrow_vector","technical_simulation_notice","warnings","quality_gate"}
    assert expected.issubset(result)
    assert result["schema"]=="XRayCobbOutput"
    assert result["film_scope_status"]=="FULL_SPINE_OK"
    assert result["landmarks_68_present"]
    assert "?" not in json.dumps(result,ensure_ascii=False)


def test_quality_rejection_and_chest_incomplete_paths():
    image=np.zeros((100,100),np.uint8)
    class Reject:
        def evaluate(self,*args,**kwargs):
            return {"accepted":False,"user_prompt_vi":"Hãy chụp lại"}
    rejected=analyze_xray(image,model=XRayLandmarkOnnx(infer_callable=lambda _:None),quality_gate=Reject(),apply_pii_redaction=False)
    assert rejected["film_scope_status"]=="QUALITY_REJECTED"
    assert "Hãy chụp lại" in rejected["user_prompt_vi"]
    xy=np.zeros((68,2),np.float32); conf=np.zeros(68,np.float32)
    for i in range(5): xy[i*4:(i+1)*4]=[[.4,i*.1],[.6,i*.1],[.4,i*.1+.01],[.6,i*.1+.01]]; conf[i*4:(i+1)*4]=.9
    class Accept:
        def evaluate(self,*args,**kwargs): return {"accepted":True,"user_prompt_vi":""}
    chest=analyze_xray(np.indices((512,256)).sum(axis=0).astype(np.uint8),model=XRayLandmarkOnnx(infer_callable=lambda _: (xy,conf)),quality_gate=Accept(),apply_pii_redaction=False)
    assert chest["film_scope_status"]=="CHEST_INCOMPLETE"
    assert "CHEST_INCOMPLETE" in chest["warnings"]
    assert "Hãy chụp lại" in chest["user_prompt_vi"]


def test_pipeline_latency_smoke():
    xy=_full_points()
    model=XRayLandmarkOnnx(infer_callable=lambda _: (xy*np.array([256,512]),np.full(68,.95,np.float32)))
    image=np.indices((512,256)).sum(axis=0).astype(np.uint8)
    import time
    start=time.perf_counter(); analyze_xray(image,model=model,apply_pii_redaction=False); elapsed=(time.perf_counter()-start)*1000
    assert elapsed < 5000


def test_conditional_torch_onnx_parity():
    torch=pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.conv=torch.nn.Conv2d(3,68,1)
        def forward(self,x): return self.conv(x)
    torch.manual_seed(9); model=Tiny().eval()
    x=torch.randn(1,3,512,256)
    dest=Path(".pytest_cache/tab2_parity_tmp.onnx")
    dest.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(model,x,str(dest),opset_version=17,input_names=["image"],output_names=["heatmaps"])
    session=ort.InferenceSession(str(dest),providers=["CPUExecutionProvider"])
    actual=session.run(None,{"image":x.numpy()})[0]
    with torch.no_grad(): expected=model(x).numpy()
    assert float(np.max(np.abs(expected-actual)))<=1e-4
    dest.unlink(missing_ok=True)
