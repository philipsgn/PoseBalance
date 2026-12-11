import csv, zipfile
from pathlib import Path
import numpy as np
from src.tab3_coach.angles_2d import compute_angles_rehab2d, compute_angles_rehab3d

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"dataset"/"REHAB24-6"

def test_archive_and_segmentation_facts_and_angles():
    with (DATA/"Segmentation.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f,delimiter=";"))
    assert len(rows)==1072 and sum(int(r["mocap_erroneous"]) for r in rows)==15
    with zipfile.ZipFile(DATA/"3d_joints.zip") as z3, zipfile.ZipFile(DATA/"2d_joints.zip") as z2:
        a3=np.load(z3.open("Ex1/PM_000-30fps.npy")); a2=np.load(z2.open("Ex1/PM_000-c17-30fps.npy"))
        assert a3.shape[1:]==(26,4) and a2.shape[1]>=2
        assert compute_angles_rehab3d(a3).shape==(len(a3),9)
        assert compute_angles_rehab2d(a2).shape==(len(a2),9)
        for ex in range(1,7):
            n3=next(n for n in z3.namelist() if n.startswith(f"Ex{ex}/") and n.endswith("-30fps.npy"))
            n2=next(n for n in z2.namelist() if n.startswith(f"Ex{ex}/") and n.endswith("-c17-30fps.npy"))
            ex3=np.load(z3.open(n3)); ex2=np.load(z2.open(n2))
            assert compute_angles_rehab3d(ex3).shape[-1]==9 and compute_angles_rehab2d(ex2).shape[-1]==9

def test_dry_run_extractor_flag(capsys):
    from scripts.extract_rehab24_gate_b import main
    assert main(["--max-videos","1","--dry-run","--output-dir","unused-cache"])==0
    assert '"task_count": 2' in capsys.readouterr().out

def test_fsm_coach_and_rep_evaluation():
    from src.tab3_coach import ExerciseCoach, evaluate_rep_correctness
    coach=ExerciseCoach(6,target_reps=5)
    out={}
    for knee in (170.0, 125.0, 88.0, 130.0, 170.0):
        out=coach.update(np.array([165,165,40,40,165,165,knee,knee,15],dtype=np.float32))
    assert out["total_reps"]==1 and out["correct_reps"]==1
    assert "\u0111\u00fang 1" in out["rep_label"] and "?" not in out["rep_label"]
    seq=np.array([[165,165,40,40,165,165,k,k,15] for k in (170,120,82,120,170)],dtype=np.float32)
    assert evaluate_rep_correctness(6,seq)["correct"]==1
