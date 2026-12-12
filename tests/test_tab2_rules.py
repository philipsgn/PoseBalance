import cv2
import numpy as np
import pytest
from pathlib import Path
from src.tab2_xray import (redact_border_pii, FilmScopeStatus, evaluate_film_scope,
                           compute_cobb_output)

def _image_with_text():
    im=np.full((512,512),180,np.uint8)
    cv2.putText(im,"PATIENT 12345",(30,25),cv2.FONT_HERSHEY_SIMPLEX,.45,255,1,cv2.LINE_AA)
    cv2.putText(im,"HOSPITAL ID",(340,505),cv2.FONT_HERSHEY_SIMPLEX,.4,255,1,cv2.LINE_AA)
    cv2.putText(im,"SPINE",(220,260),cv2.FONT_HERSHEY_SIMPLEX,.6,255,1,cv2.LINE_AA)
    return im

def test_border_text_precision_recall_center_and_latency():
    im=_image_with_text(); out,meta=redact_border_pii(im)
    # Synthetic border text components must be detected; central spine stays byte-identical.
    assert meta["redacted_regions_count"] >= 2
    assert np.array_equal(out[150:360,150:360],im[150:360,150:360])
    boxes=meta["redacted_boxes"]
    assert all(y < .08*512 or y+h > .94*512 or x < .06*512 or x+w > .94*512 for x,y,w,h in boxes)
    # Warm the OpenCV kernels, then check steady-state CPU latency over repeated scans.
    timings=[redact_border_pii(im)[1]["latency_ms"] for _ in range(11)]
    assert float(np.median(timings[1:])) < 5.0
    # Explicit manual brush override is clipped to border area.
    _,manual=redact_border_pii(im,manual_boxes=[(5,4,120,40)])
    assert manual["redacted_regions_count"] >= 1

def _scope(count, start=0):
    xy=np.zeros((68,2),float)
    for i in range(17):
        y=i*10
        xy[i*4:(i+1)*4]=[[8,y],[12,y],[8,y+4],[12,y+4]]
    conf=np.zeros(68); conf[start*4:(start+count)*4]=.9
    return evaluate_film_scope(xy,conf)

def test_film_scope_three_states():
    full=_scope(17)
    assert full["film_scope_status"] is FilmScopeStatus.FULL_SPINE_OK and full["forward_to_tab3"]
    partial=_scope(8,2)
    assert partial["film_scope_status"] is FilmScopeStatus.PARTIAL_REGIONAL_ONLY
    assert partial["forward_to_tab3"] is False
    assert partial["warning"] == "Phim chụp tách vùng — Chỉ mang tính tham khảo cục bộ"
    chest=_scope(5)
    assert chest["film_scope_status"] is FilmScopeStatus.CHEST_INCOMPLETE
    assert chest["forward_to_tab3"] is False
    assert chest["user_prompt_vi"] == "Hãy chụp lại phim toàn trục cột sống"

def test_aasce_50_scan_cobb_max_matches_reference():
    root=Path("dataset/AASCE/train_txt")
    lm_path=root/"landmarks.csv"; angles_path=root/"angles.csv"
    if not lm_path.exists() or not angles_path.exists(): pytest.skip("AASCE training labels unavailable")
    landmarks=np.loadtxt(lm_path,delimiter=",")[:50]
    angles=np.loadtxt(angles_path,delimiter=",")[:50]
    # Coordinates are normalized; labels are validated at dataset scale by the dataset dimensions.
    # Preserve 1:1 CSV rows and use their physical aspect ratio.
    image_dir=Path("dataset/AASCE/train")
    files=sorted(image_dir.glob("*.jpg"))
    # Dataset row ordering follows filenames.csv when available.
    names_path=root/"filenames.csv"
    names=np.loadtxt(names_path,dtype=str,delimiter=",").reshape(-1)[:50] if names_path.exists() else [p.name for p in files[:50]]
    errors=[]
    for row,ref,name in zip(landmarks,angles,names):
        image=cv2.imread(str(image_dir/str(name)))
        if image is None:
            matches=list(image_dir.glob(str(name)+"*.jpg"))
            if not matches: continue
            image=cv2.imread(str(matches[0]))
        h,w=image.shape[:2]
        result=compute_cobb_output(row,w,h)
        errors.append(abs(result["cobb_angles_deg"]["cobb_max"]-float(np.max(ref))))
    assert len(errors)>=40
    assert float(np.mean(errors)) < .05

def test_csvl_ap_laterality_and_arrow():
    # Rectangular endplates with a smoothly changing orientation; apex moved to either side of L5.
    def landmarks(apex_x):
        out=np.zeros((17,4,2),float)
        for i in range(17):
            y=i*10.0; x=100+(apex_x-100)*np.exp(-((i-8)/2.0)**2)
            out[i]=[[x-5,y],[x+5,y],[x-5,y+4],[x+5,y+4]]
        out[16,:,0]=100
        return out.reshape(68,2)
    left=compute_cobb_output(landmarks(80))
    right=compute_cobb_output(landmarks(120))
    assert left["convexity_direction"]=="Lồi Phải"
    assert right["convexity_direction"]=="Lồi Trái"
    assert left["csvl_apex_offset_norm"] < 0 < right["csvl_apex_offset_norm"]
    assert left["convexity_arrow_vector"]["start_xy"] != left["convexity_arrow_vector"]["end_xy"]
