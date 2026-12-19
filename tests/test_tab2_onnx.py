from __future__ import annotations
import json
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
        hm=np.zeros((1,68,128,64),np.float32)
        for i,(x,y) in enumerate(xy): hm[0,i,int(y*127),int(x*63)]=10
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
    assert chest["detected_vertebrae_count"] == 5
    assert chest["forward_to_tab3"] is False


def test_partial_film_only_uses_contiguous_region_and_cannot_forward():
    xy = _full_points().copy()
    conf = np.zeros(68, dtype=np.float32)
    conf[8:32] = .95  # Six consecutive vertebrae.
    conf[52:60] = .95  # Two isolated vertebrae elsewhere.
    image = np.indices((512,256)).sum(axis=0).astype(np.uint8)
    def analyze(points):
        model = XRayLandmarkOnnx(session=_Session([points[None], conf[None]]))
        return analyze_xray(image, model=model, apply_pii_redaction=False)
    result = analyze(xy)
    xy[32, 0] = np.nan  # An unused, low-confidence corner may be non-finite.
    altered = analyze(xy)
    assert result["film_scope_status"] == "PARTIAL_REGIONAL_ONLY"
    assert result["detected_vertebrae_count"] == 8
    assert result["regional_tilt_deg"] == altered["regional_tilt_deg"]
    assert np.isfinite(result["regional_tilt_deg"])
    assert all(value is None for value in result["cobb_angles_deg"].values())
    assert result["convexity_direction"] is None
    assert result["landmarks_68_present"] is False
    assert result["forward_to_tab3"] is False


def test_degenerate_predictions_never_emit_cobb_or_forward():
    image = np.indices((512,256)).sum(axis=0).astype(np.uint8)
    model = XRayLandmarkOnnx(infer_callable=lambda _: (np.full((68,2), .5), np.full(68, .95)))
    result = analyze_xray(image, model=model, apply_pii_redaction=False)
    assert result["film_scope_status"] == "CHEST_INCOMPLETE"
    assert result["detected_vertebrae_count"] == 0
    assert all(value is None for value in result["cobb_angles_deg"].values())
    assert result["forward_to_tab3"] is False


def test_full_scope_solver_excludes_low_confidence_geometry():
    xy = _full_points()
    conf = np.full(68, .95, dtype=np.float32)
    conf[:20] = .1
    image = np.indices((512,256)).sum(axis=0).astype(np.uint8)

    def analyze(points):
        model = XRayLandmarkOnnx(infer_callable=lambda _: (points, conf))
        return analyze_xray(image, model=model, apply_pii_redaction=False)

    baseline = analyze(xy)
    xy[:4] = .5
    xy[4] = np.nan
    altered = analyze(xy)
    assert altered["film_scope_status"] == "FULL_SPINE_OK"
    assert altered["detected_vertebrae_count"] == 12
    assert altered["forward_to_tab3"] is True
    assert altered["cobb_angles_deg"] == baseline["cobb_angles_deg"]


def test_pipeline_latency_smoke():
    xy=_full_points()
    model=XRayLandmarkOnnx(infer_callable=lambda _: (xy*np.array([256,512]),np.full(68,.95,np.float32)))
    image=np.indices((512,256)).sum(axis=0).astype(np.uint8)
    import time
    start=time.perf_counter(); analyze_xray(image,model=model,apply_pii_redaction=False); elapsed=(time.perf_counter()-start)*1000
    assert elapsed < 5000


def test_conditional_torch_onnx_parity(tmp_path):
    torch=pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.conv=torch.nn.Conv2d(3,68,1)
        def forward(self,x): return self.conv(x)
    torch.manual_seed(9); model=Tiny().eval()
    x=torch.randn(1,3,512,256)
    dest=tmp_path / "tab2_parity.onnx"
    import inspect
    export_kw={"dynamo":False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model,x,str(dest),opset_version=17,input_names=["image"],output_names=["heatmaps"],**export_kw)
    session=ort.InferenceSession(str(dest),providers=["CPUExecutionProvider"])
    actual=session.run(None,{"image":x.numpy()})[0]
    with torch.no_grad(): expected=model(x).numpy()
    assert float(np.max(np.abs(expected-actual)))<=1e-4


def test_phone_affine_targets_align_with_pixels():
    from scripts.train_tab2_cloud import phone_capture
    class FixedRng:
        def uniform(self,*args):return 10.
        def random(self):return 1.
        def normal(self,*args):return np.zeros(args[-1])
    xy=_full_points()
    image=np.zeros((512,256),np.uint8)
    for x,y in xy:image[int(round(y*512)),int(round(x*256))]=255
    augmented,points=phone_capture(image,FixedRng(),landmarks=xy)
    mat=cv2.getRotationMatrix2D((128,256),10.,1.)
    expected=(xy*np.array([256,512]))@mat[:,:2].T+mat[:,2]
    np.testing.assert_allclose(points*np.array([256,512]),expected,atol=1e-4)
    assert not np.allclose(points,xy)
    for x,y in expected:
        ix,iy=int(round(x)),int(round(y))
        assert augmented[max(0,iy-2):iy+3,max(0,ix-2):ix+3].max()>0


def test_gate_c_selection_uses_cv_cobb_not_holdout_or_nme():
    from scripts.train_tab2_cloud import select_gate_c_winner
    base={'cv_cobb_mae_mean':5.,'cv_nme_mean':.01,'holdout':{'Main_Cobb_MAE':0.}}
    alt={'cv_cobb_mae_mean':3.9,'cv_nme_mean':.1,'holdout':{'Main_Cobb_MAE':100.}}
    assert select_gate_c_winner({'hrnet_w18':base,'rtmpose_s':alt})=='rtmpose_s'
    alt['cv_cobb_mae_mean']=4.5
    assert select_gate_c_winner({'hrnet_w18':base,'rtmpose_s':alt})=='hrnet_w18'


def test_patient_grouping_matches_frozen_audit():
    from scripts.train_tab2_cloud import patient_group,load_aasce
    from scripts.eda_audit_all import _extract_aasce_patient_id
    data=load_aasce()
    assert all(patient_group(n)==_extract_aasce_patient_id(n) for n in data['filenames'])


@pytest.mark.parametrize("candidate",["hrnet_w18","rtmpose_s","rtmpose_m"])
def test_actual_candidate_loss_export_and_runtime_decode(candidate,tmp_path):
    import os,sys
    torch=pytest.importorskip("torch")
    pytest.importorskip("timm");pytest.importorskip("onnx")
    ort=pytest.importorskip("onnxruntime")
    if candidate != "hrnet_w18":
        pytest.importorskip("mmpose")
    from scripts.train_tab2_cloud import build_model,_compute_landmark_loss,_model_predict,_export_onnx
    torch.set_num_threads(4);torch.manual_seed(42)
    model=build_model(candidate,pretrained=False)
    x=torch.randn(2,3,512,256)
    if candidate != "hrnet_w18":
        assert type(model.estimator.backbone).__name__ == "CSPNeXt"
        assert type(model.estimator.head).__name__ == "RTMCCHead"
        model.eval()
        with torch.no_grad():
            sx, sy = model(x)
            assert sx.shape == (2, 68, 384) and sy.shape == (2, 68, 512)
            raw_xy, raw_score = model.estimator.head.decoder.decode(sx.numpy(), sy.numpy())
            target = np.where(raw_score[..., None] > 0, raw_xy / [192, 256], 0)
            decoded, score = _model_predict(model, x)
            np.testing.assert_allclose(decoded.numpy(), target, atol=1e-7, rtol=0)
            np.testing.assert_allclose(score.numpy(), raw_score.clip(0, 1), atol=1e-7, rtol=0)
        model.train()
    loss=_compute_landmark_loss(model,x,torch.from_numpy(np.repeat(_full_points()[None],2,axis=0)))
    assert torch.isfinite(loss);loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    path=tmp_path/f'{candidate}.onnx'
    result=_export_onnx(model,path,'cpu')
    assert result['parity_max_abs']<=1e-4 and all(not m.training for m in model.modules())
    session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
    raw=session.run(None,{session.get_inputs()[0].name:x[:1].numpy()})
    xy,conf=XRayLandmarkOnnx(session=session).decode_outputs(raw)
    with torch.no_grad():expected,expected_conf=_model_predict(model,x[:1])
    np.testing.assert_allclose(xy,expected.numpy()[0],atol=1e-4,rtol=0)
    np.testing.assert_allclose(conf,expected_conf.numpy()[0],atol=1e-4,rtol=0)


def test_smape_matches_documented_formula_and_pixel_diagonal_nme(monkeypatch):
    from scripts.train_tab2_cloud import compute_metrics
    import src.tab2_xray.cobb_solver as solver
    monkeypatch.setattr(solver,'compute_cobb_output',lambda *a,**k:{'cobb_angles_deg':{'main_thoracic':30.,'proximal_thoracic':20.,'thoracolumbar_lumbar':10.},'convexity_direction':'L'})
    xy=_full_points()[None];pred=xy+np.array([.01,.02],np.float32)
    result=compute_metrics(pred,xy,np.array([[60.,40.,20.]]),image_sizes=np.array([[256,512]]))
    assert result['SMAPE']==pytest.approx(100/3,abs=1e-5)
    pixels=xy[0]*[256,512]
    expected=np.linalg.norm(np.array([.01,.02])*[256,512])/np.linalg.norm(pixels.max(0)-pixels.min(0))
    assert result['NME']==pytest.approx(expected,rel=1e-5)


def test_yolo_cleanup_rejects_outside_models_directory(tmp_path):
    from scripts.train_tab2_cloud import train_yolo11n_pose_baseline
    with pytest.raises(ValueError,match='child of repository models'):
        train_yolo11n_pose_baseline({},work_dir=tmp_path)


def test_training_memory_probe_cpu_path_never_claims_gpu(tmp_path):
    torch=pytest.importorskip('torch')
    pytest.importorskip('mmpose')
    from scripts.train_tab2_cloud import load_aasce,training_memory_probe
    torch.set_num_threads(4)
    report=training_memory_probe(load_aasce(),batch_size=1,device='cpu',candidates=('rtmpose_s',),output_path=tmp_path/'probe.json')
    assert report['status']=='VERIFIED_CPU_PROBE_ONLY' and report['optimizer_steps']==2
    row=report['candidates']['rtmpose_s']
    assert len(row['losses'])==2 and row['successful_optimizer_steps']==row['attempts']==2
    assert row['peak_allocated_bytes'] is None and not row['amp']
    assert json.loads((tmp_path/'probe.json').read_text())['status']=='VERIFIED_CPU_PROBE_ONLY'


def test_training_memory_probe_requires_real_cuda(monkeypatch):
    torch=pytest.importorskip('torch')
    from scripts.train_tab2_cloud import training_memory_probe
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='GPU memory cannot be verified on CPU'):
        training_memory_probe({},device='cuda')
