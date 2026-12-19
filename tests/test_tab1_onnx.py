import pickle
from pathlib import Path
import numpy as np
import pytest
from src.tab1_gait.gait_preprocessor import preprocess_gait_sequence, pose_frames_to_array, apply_ablation1_perturbation
from src.tab1_gait.gait_inference import GaitClassifierOnnx

def sample():
    a=np.zeros((30,17,3),np.float32); a[:,:,2]=1
    a[:,5,:2]=[.4,.3]; a[:,6,:2]=[.6,.3]; a[:,11,:2]=[.42,.6]; a[:,12,:2]=[.58,.6]
    a[:,0,:2]=[.5,.2]; return a

def test_scale_translation_invariance():
    a=sample(); s,p=preprocess_gait_sequence(a)
    b=a.copy(); b[:,:,:2]=b[:,:,:2]*800+np.array([73,-21]); sb,pb=preprocess_gait_sequence(b)
    np.testing.assert_allclose(s,sb,atol=1e-5); assert p==pytest.approx(pb,abs=1e-5)

@pytest.mark.parametrize("size",[(640,360),(360,640)])
def test_video_pose_and_pixel_pose_have_same_geometry(size):
    pixels=sample()
    pixels[...,:2]*=300
    pixels[:,5:7,0]+=25
    normalized=pixels.copy()
    normalized[...,:2]/=size
    expected,pixel_pav=preprocess_gait_sequence(pixels)
    observed,video_pav=preprocess_gait_sequence(normalized,image_size=size)
    np.testing.assert_allclose(observed,expected,atol=1e-6)
    assert video_pav==pytest.approx(pixel_pav,abs=1e-5)
    _,unscaled_pav=preprocess_gait_sequence(normalized)
    assert abs(unscaled_pav["trunk_tilt_deg"]-pixel_pav["trunk_tilt_deg"])>5

def test_ablation_perturbs_and_drops():
    a=sample(); b=apply_ablation1_perturbation(a,noise_std=.1,joint_dropout=.3,frame_dropout=.3,domain_shift_scale=.05,seed=2)
    assert b.shape==a.shape and not np.array_equal(a,b) and np.any(np.all(b==0,axis=(1,2)))

def test_train_tab1_loader_and_helpers():
    from scripts.train_tab1_cloud import compute_risk_coverage_curve, index_scoliosis1k_pkls, select_gate_a_winner
    idx = index_scoliosis1k_pkls()
    if idx:
        assert len(idx) == 1493
    y = np.array([0, 1, 2, 0, 1, 2])
    probs = np.array([[.9,.05,.05],[.1,.8,.1],[.1,.1,.8],[.6,.2,.2],[.4,.3,.3],[.34,.33,.33]])
    curve = compute_risk_coverage_curve(y, probs)
    assert len(curve) == 7 and curve[0]["macro_f1"] >= curve[-1]["macro_f1"]
    assert select_gate_a_winner({
        "DRF": {"validation_macro_f1_summary": {"mean": 0.80}, "onnx_cpu_clip_ms": 20.0},
        "CTR-GCN-lite": {"validation_macro_f1_summary": {"mean": 0.805}, "onnx_cpu_clip_ms": 19.0},
    }) == "DRF"
    assert select_gate_a_winner({
        "DRF": {"validation_macro_f1_summary": {"mean": 0.80}, "onnx_cpu_clip_ms": 20.0},
        "CTR-GCN-lite": {"validation_macro_f1_summary": {"mean": 0.815}, "onnx_cpu_clip_ms": 19.0},
    }) == "CTR-GCN-lite"

def test_real_pickle_load_if_available():
    root=Path("dataset/Scoliosis1k/extracted/Scoliosis1K-pose-pkl/00000")
    f=next(root.rglob("*.pkl"),None) if root.exists() else None
    if f is None: pytest.skip("Scoliosis1K sample absent")
    with f.open("rb") as h: a=pickle.load(h)
    assert np.asarray(a).shape==(300,17,3); sk,_=preprocess_gait_sequence(a); assert sk.shape==(3,120,17)

class Input:
    def __init__(self,name): self.name=name
class Session:
    def __init__(self,*a,**kw): pass
    def get_inputs(self): return [Input("skeleton"),Input("pav")]
    def run(self,*a): return [np.array([[0.,2.,-1.]],np.float32)]

def test_inference_contract_and_units():
    result=GaitClassifierOnnx(inference_session_cls=Session).predict(np.zeros((3,120,17),np.float32),{"shd_norm":.1,"phd_norm":.2,"trunk_tilt_deg":3})
    assert result["schema"]=="GaitScreeningOutput" and result["sequence_frames"]==120
    assert result["predicted_class"]=="Neutral" and set(result["probabilities"])=={"Negative","Neutral","Positive"}
    assert result["positive_vs_rest_threshold"] == 0.7740661849134934
    assert result["screening_signal"] == "NO_SIGNAL"
    assert result["screening_signal_vi"] == "Chưa ghi nhận tín hiệu bất thường rõ"
    assert "nguy cơ cao" not in str(result).lower()
    assert "cm" not in str(result).lower() and "mm" not in str(result).lower()


def test_uncertain_gait_logits_do_not_emit_class():
    class UniformSession(Session):
        def run(self,*args): return [np.zeros((1,3),np.float32)]

    model=GaitClassifierOnnx(inference_session_cls=UniformSession)
    skeleton,pav=preprocess_gait_sequence(sample())
    result=model.predict(skeleton,pav)
    assert result["predicted_class"] is None
    assert result["selective_prediction"]["accepted"] is False


@pytest.mark.parametrize("logits, expected", [([100, 0, -100], 1.0), ([np.nan, 0, 0], None)])
def test_gait_softmax_can_saturate_and_invalid_logits_abstain(logits, expected):
    class FixedSession(Session):
        def run(self, *args):
            return [np.asarray([logits], dtype=np.float32)]

    result = GaitClassifierOnnx(inference_session_cls=FixedSession).predict(
        np.zeros((3, 120, 17), dtype=np.float32))
    assert result["selective_prediction"]["confidence"] == expected
    if expected is None:
        assert result["selective_prediction"]["reason"] == "NONFINITE_MODEL_OUTPUT"
        assert result["predicted_class"] is None


def test_gait_clip_retakes_invalid_capture_without_calling_onnx():
    class NoInference(Session):
        def run(self, *args):
            pytest.fail("Invalid capture entered ONNX")

    model = GaitClassifierOnnx(inference_session_cls=NoInference)
    cases = [([None, None], "NO_POSE"),
             ([{"timestamp_ms": 30}, {"timestamp_ms": 20}], "INVALID_TIMESTAMPS"),
             ([{"timestamp_ms": "invalid"}], "INVALID_TIMESTAMPS"),
             ([{"timestamp_ms": 30, "keypoints": []}], "MISSING_TORSO_ANCHORS")]
    for frames, reason in cases:
        result = model.predict_clip(frames, image_size=(640, 360))
        assert result["predicted_class"] is None and result["probabilities"] is None
        assert result["selective_prediction"]["reason"] == reason


def test_conditional_torch_onnx_parity():
    torch=pytest.importorskip("torch"); pytest.importorskip("onnx"); pytest.importorskip("onnxruntime")
    from scripts.train_tab1_cloud import build_model, export_onnx
    model=build_model("DRF"); diff, _ = export_onnx(model,Path(".tmp_test_tab1.onnx")); assert diff<=1e-4
    Path(".tmp_test_tab1.onnx").unlink(missing_ok=True)


def test_internal_validation_requires_real_subject_map():
    from scripts.train_tab1_cloud import internal_validation_indices
    with pytest.raises(ValueError, match="Subject-disjoint"):
        internal_validation_indices(np.array([0,1,2]), ["a","b","c"], None)
    ids=[str(i) for i in range(30)]
    subjects={sid:str(int(sid)//3) for sid in ids}
    y=np.array([i%3 for i in range(30)])
    tr,va=internal_validation_indices(y,ids,subjects)
    assert not ({subjects[ids[i]] for i in tr} & {subjects[ids[i]] for i in va})
    assert set(y[tr]) == set(y[va]) == {0,1,2}


def test_quality_floor_rejects_collapse_and_baseline():
    from scripts.train_tab1_cloud import passes_quality_floor
    info={"macro_f1_summary":{"mean":.2},"majority_baseline_macro_f1":.239,
          "per_seed":[{"recall_negative":1.,"recall_neutral":0.,"recall_positive":0.}]}
    assert not passes_quality_floor(info)
    info["macro_f1_summary"]["mean"]=.8
    assert not passes_quality_floor(info)


def test_gate_a_requires_three_distinct_noncollapsed_seeds():
    from scripts.train_tab1_cloud import passes_quality_floor
    runs=[{'seed':s,'recall_negative':.8,'recall_neutral':.4,'recall_positive':.6} for s in [42,43,44]]
    info={'macro_f1_summary':{'mean':.6},'majority_baseline_macro_f1':.239,'per_seed':runs}
    assert passes_quality_floor(info)
    info['per_seed']=runs[:1]
    assert not passes_quality_floor(info)
    info['per_seed']=[runs[0]]*3
    assert not passes_quality_floor(info)


def test_gate_a_uses_requested_test_majority_acceptance_floor():
    from scripts.train_tab1_cloud import majority_reference_baselines,passes_quality_floor
    train=np.repeat([0,1,2],[596,74,74]);test=np.repeat([0,1,2],[204,126,419])
    baseline=majority_reference_baselines(train,test)
    assert baseline['train_majority_baseline_macro_f1']==pytest.approx(.14270724029380902)
    assert baseline['majority_baseline_macro_f1']==pytest.approx(.23915525114155253)
    info={**baseline,'macro_f1_summary':{'mean':.2243},'per_seed':[
        {'seed':seed,'recall_negative':.2,'recall_neutral':.2,'recall_positive':.2} for seed in [42,43,44]]}
    assert not passes_quality_floor(info)


def test_frozen_sequence_validation_matches_local_labels(monkeypatch):
    import json
    from scripts import train_tab1_cloud as training
    official=json.loads(training.SPLIT_PATH.read_text(encoding="utf-8"))
    lookup=training.index_scoliosis1k_pkls()
    if not lookup: pytest.skip("Local labels absent")
    ids=official["TRAIN_SET"]; test_ids=official["TEST_SET"]
    labels=np.array([training.CLASSES.index(lookup[s][1]) for s in ids])
    tri,vai=training.verify_sequence_manifest(labels,ids,test_ids)
    assert (len(tri),len(vai),len(test_ids))==(595,149,749)
    assert np.bincount(labels[tri],minlength=3).tolist()==[477,59,59]
    assert np.bincount(labels[vai],minlength=3).tolist()==[119,15,15]
    assert set(tri).isdisjoint(vai) and set(tri)|set(vai)==set(range(744))
    assert set(ids).isdisjoint(test_ids)
    for a,b in zip((tri,vai),training.sequence_validation_indices(labels,ids)):
        np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError,match="membership mismatch"):
        training.verify_sequence_manifest(labels,list(reversed(ids)),test_ids)


def test_sequence_training_runs_without_subject_mapping(tmp_path,monkeypatch):
    import json
    torch=pytest.importorskip("torch")
    from scripts import train_tab1_cloud as training
    torch.set_num_threads(4)
    split={"TRAIN_SET":[f"fit{i}" for i in range(30)],"TEST_SET":[f"test{i}" for i in range(9)]}
    path=tmp_path/"split.json";path.write_text(json.dumps(split),encoding="utf-8")
    monkeypatch.setattr(training,"SPLIT_PATH",path)
    rows=lambda n:[(sample(),i%3) for i in range(n)]
    monkeypatch.setattr(training,"load_samples",lambda **kw:{"TRAIN_SET":rows(30),"TEST_SET":rows(9)})
    model,report=training.train_and_evaluate(epochs=1,batch_size=8,device="cpu")
    assert report["evaluation_unit"]=="sequence"
    assert report["participant_independence"]=="NOT_ESTABLISHED"
    assert (report["fit_sequences"],report["validation_sequences"])==(24,6)
    assert len(report["per_seed"])==3
    assert report["macro_f1_summary"]["n"]==3
    assert report["macro_f1_summary"]["sd"] is not None
    assert "not a participant-clustered CI" in report["uncertainty_note"]
    assert all(arm["macro_f1_summary"]["n"]==3 for arm in report["ablation_1"].values())
    assert all(len(arm["per_seed"])==3 for arm in report["ablation_1"].values())
    selected=max(report["validation_per_seed"],key=lambda row:row["macro_f1"])
    assert report["selected_seed"]==selected["seed"]
    with pytest.raises(ValueError,match="genuine mapping"):
        training.train_and_evaluate(epochs=1,device="cpu",validation_unit="subject")


def test_seed_summary_reports_sample_sd_and_conditional_ci():
    from scripts.train_tab1_cloud import _ci95
    summary=_ci95([.2,.4,.6])
    assert summary["mean"]==pytest.approx(.4)
    assert summary["sd"]==pytest.approx(.2)  # sample SD, not population SD
    assert summary["n"]==3
    assert summary["ci95_half"]==pytest.approx(.4969)
    assert summary["ci_method"]=="student_t"
    assert "not a participant-clustered CI" in summary["uncertainty_note"]
    single=_ci95([.4])
    assert single["sd"] is None and single["ci95_half"] is None
    assert single["ci_method"]=="not_estimable"
    with pytest.raises(ValueError):_ci95([])
    with pytest.raises(ValueError):_ci95([.4,float("nan")])


def test_notebook02_displays_sd_separately_from_ci(capsys):
    import json
    from scripts.train_tab1_cloud import _ci95,SEED_UNCERTAINTY_NOTE
    notebook=json.loads(Path("notebooks/02_tab1_gait_gate_a_gpu.ipynb").read_text(encoding="utf-8"))
    for i,cell in enumerate(notebook["cells"]):
        if cell["cell_type"]=="code":compile("".join(cell["source"]),f"cell{i}","exec")
    source="".join(notebook["cells"][5]["source"])
    display=source[source.index("# SD and CI"):source.index("zip_out = Path(")]
    summary=_ci95([.2,.4,.6]);arm={"clean":{"macro_f1_summary":summary}}
    candidate={"validation_macro_f1_summary":summary,"macro_f1_summary":summary,
               "recall_neutral_summary":summary,"ablation_1":arm}
    report={"uncertainty_note":SEED_UNCERTAINTY_NOTE,"candidates":{"DRF":candidate},
            "ablation_1_clean_trained_baseline":arm}
    exec(display,{"report":report})
    output=capsys.readouterr().out
    assert "0.4000 +/- 0.2000 (sample SD; n=3)" in output
    assert "95% seed-mean CI half-width=0.4969" in output
    assert "Clean-training baseline / clean" in output
    assert "not a participant-clustered CI" in output


def test_dropout_torso_normalization_is_translation_invariant():
    a=sample();b=a.copy();b[...,:2]+=np.array([1000.,-500.],np.float32)
    def corrupt(arr):
        return apply_ablation1_perturbation(arr,noise_std=0,joint_dropout=.2,frame_dropout=.1,seed=42)
    damaged=corrupt(a)
    x,pav=preprocess_gait_sequence(damaged,frames=len(a))
    shifted,shifted_pav=preprocess_gait_sequence(corrupt(b),frames=len(a))
    np.testing.assert_allclose(x,shifted,atol=5e-4)
    assert pav==pytest.approx(shifted_pav,abs=.01)
    np.testing.assert_array_equal(x[2],damaged[...,2])
    assert np.isfinite(x).all()
    all_missing=np.ones_like(a);all_missing[...,2]=0
    empty,empty_pav=preprocess_gait_sequence(all_missing)
    assert not empty.any() and not any(empty_pav.values())


def test_gate_failure_reasons_preserve_class_recall_veto():
    from scripts.train_tab1_cloud import quality_failure_reasons,passes_quality_floor
    info={"macro_f1_summary":{"mean":.4},"majority_baseline_macro_f1":.239,
          "per_seed":[{"seed":s,"recall_negative":.8,"recall_neutral":.2,"recall_positive":.5} for s in [42,43,44]]}
    assert not quality_failure_reasons(info)
    info["per_seed"][0]["recall_neutral"]=0
    assert "Seed 42: neutral recall is zero" in quality_failure_reasons(info)
    assert not passes_quality_floor(info)
    info["per_seed"][0]["recall_neutral"]=.2
    info["macro_f1_summary"]["mean"]=float("nan")
    assert not passes_quality_floor(info)


@pytest.mark.parametrize("code,fresh",[(2,True),(1,True),(2,False)])
def test_notebook02_retains_quality_fail_and_propagates_runtime_error(tmp_path,monkeypatch,code,fresh):
    import json,sys,types,subprocess,zipfile,os
    notebook=json.loads(Path("notebooks/02_tab1_gait_gate_a_gpu.ipynb").read_text(encoding="utf-8"))
    for i,cell in enumerate(notebook["cells"]):
        if cell["cell_type"]=="code":compile("".join(cell["source"]),f"cell{i}","exec")
    working=tmp_path/"working";working.mkdir()
    repo=tmp_path/"repo";(repo/"splits").mkdir(parents=True);(repo/"models").mkdir()
    result_path=repo/"splits"/"gate_a_results.json"
    report={"status":"FAIL","completion_status":"TRAINING_COMPLETED_GATE_FAIL","winner":None,
            "quality_failure_reasons":["Seed 42: neutral recall is zero"]}
    if not fresh:
        result_path.write_text(json.dumps(report));os.utime(result_path,(1,1))
    def fake_popen(*args,**kwargs):
        assert "--train" not in args[0] and "--validation-unit" in args[0]
        if fresh:
            report["run_id"]=args[0][args[0].index("--run-id")+1]
            result_path.write_text(json.dumps(report))
        return types.SimpleNamespace(stdout=["simulated training log\n"],wait=lambda:code)
    monkeypatch.setattr(subprocess,"Popen",fake_popen)
    monkeypatch.setitem(sys.modules,"torch",types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True)))
    source="".join(notebook["cells"][4]["source"]).replace("/kaggle/working/",working.as_posix()+"/")
    scope={"REPO_DIR":repo,"DATA_ROOT":tmp_path}
    if code==2 and fresh:exec(source,scope)
    else:
        with pytest.raises(subprocess.CalledProcessError):exec(source,scope)
    with zipfile.ZipFile(working/"notebook02_diagnostics.zip") as z:
        assert "notebook02_training.log" in z.namelist()
        assert ("splits/gate_a_results.json" in z.namelist())==fresh
    assert json.loads(result_path.read_text())["winner"] is None
