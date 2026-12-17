"""Tab 3: REHAB24-6 analytical geometry, coaching and safety tools."""
from .angles_2d import ANGLE_NAMES, EXERCISE_META, angles_to_dict, compute_angles_coco17, compute_angles_rehab2d, compute_angles_rehab3d
from .exercise_fsm import ExerciseCoach, ExerciseFSM, evaluate_rep_correctness
from .safety_guardrails import check_user_query_safety, evaluate_cobb_safety
from .set_analytics import WorkoutSetTracker
from .calibrator import coco17_joint_confidences_to_angles9
from .ft1_checkpoint_onnx import score_ft1_rep
from .web_runtime import (
    Ft1WebCoachAdapter,
    WebAngleCalibratorOnnx,
    WebExerciseCoach,
    WebFt1CheckpointOnnx,
    build_calibrator_window,
)

AngleCalibratorOnnx = WebAngleCalibratorOnnx
Ft1CheckpointOnnx = WebFt1CheckpointOnnx

__all__ = [
    "ANGLE_NAMES", "EXERCISE_META", "angles_to_dict", "compute_angles_coco17", "compute_angles_rehab2d",
    "compute_angles_rehab3d", "ExerciseCoach", "ExerciseFSM", "evaluate_rep_correctness",
    "check_user_query_safety", "evaluate_cobb_safety", "WorkoutSetTracker", "AngleCalibratorOnnx",
    "build_calibrator_window", "coco17_joint_confidences_to_angles9", "Ft1CheckpointOnnx",
    "Ft1WebCoachAdapter", "WebAngleCalibratorOnnx", "WebExerciseCoach", "WebFt1CheckpointOnnx", "score_ft1_rep",
]
