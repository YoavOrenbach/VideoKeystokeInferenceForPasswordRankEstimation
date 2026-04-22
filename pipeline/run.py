"""
run.py
------
Orchestrates the full video keystroke inference pipeline.

Calls each stage in sequence: smartphone tracking → initial hand tracking
(MediaPipe + optical flow) → sub-pixel finger tracking (SAM3 + slot tracker) →
touch estimation → keystroke classification (R3D-18 ensemble) →
video probability mapping → backspace post-processing → password rank
computation. Intermediate results are cached per-video under <data_dir> so
individual stages can be re-run without reprocessing earlier ones.
"""

import os
from pipeline.keyboard_tracker import track_smartphone
from pipeline.keystroke_classifier import train_ensemble, inference_ensemble, load_predicted_keystrokes
from pipeline.rank_password import compute_password_rank
from pipeline.hand_tracking import collect_finger_data
from pipeline.finger_tracking import track_fingers
from pipeline.touch_estimator import estimate_touch_points, load_touch_data
from pipeline.video_keystroke_probs import create_video_keystroke_probs, handle_backspace


def run_pipeline(video_path, password, data_dir, num_hands, fingertips, num_fingertips,
                 mediapipe_model_path, sam3_model_path, aprior_path, pesrank_trianed_path, esrank_b, esrank_gamma,
                 distance, view, keyboard_type, post_process, use_sam_pts, gaussian_sigma_const):
    """
    Execute the full video keystroke inference pipeline end-to-end.

    Intermediate results are cached under <data_dir>/<parent_folder>/<video_name>/
    so individual stages can be re-run without reprocessing earlier ones.

    Args:
        video_path: Path to the input video file.
        password: Plaintext password typed in the video (used for rank evaluation).
        data_dir: Root output directory for all intermediate and final results.
        num_hands: Number of hands visible in the video (1 or 2).
        fingertips: List of finger names to track, e.g. ["thumb"].
        num_fingertips: Total number of fingertips (num_hands * len(fingertips)).
        mediapipe_model_path: Path to the MediaPipe hand_landmarker.task file.
        sam3_model_path: Path to the SAM3 model weights file (sam3.pt).
        aprior_path: Path to the pre-computed a-priori distribution .pkl file.
        pesrank_trianed_path: Path to a trained PESrank model (empty string to skip).
        esrank_b: B parameter for the ESrank algorithm.
        esrank_gamma: Gamma parameter for the ESrank algorithm.
        distance: Camera distance — "close", "far", or "very far".
        view: Camera orientation — "front", "side", or "angle".
        keyboard_type: Keyboard variant — "gboard", "apple", or "samsung".
        post_process: If True, apply backspace post-processing to predicted keystrokes.
        use_sam_pts: If True, use SAM3 finger tracks; otherwise use MediaPipe points.
        gaussian_sigma_const: Coefficient of the probability Gaussian.
    """
    if not os.path.exists(sam3_model_path):
        print("SAM3 model not found. Exiting...")
        return
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    parent_dir_name = os.path.basename(os.path.dirname(video_path))
    data_path = os.path.join(data_dir, parent_dir_name, video_name)
    os.makedirs(data_path, exist_ok=True)

    # 1. Track smartphone corners:
    track_smartphone(video_path, data_path, view=view, distance=distance, use_sam3=True, sam3_model_path=sam3_model_path)

    # 2. Track fingers with MediaPipe to guide segmentation
    collect_finger_data(video_path, data_path, fingertips, num_hands, mediapipe_model_path)

    # 3. Track fingers using SAM3 segmentation and custom finger tracking
    track_fingers(video_path, data_path, fingertips, num_fingertips, view, distance, sam3_model_path)

    # 4. Estimate touch points
    estimate_touch_points(video_path, data_path, num_fingertips, view, use_sam_pts)
    typing_finger_data, keystroke_finger_data, all_peak_indices = load_touch_data(data_path)

    # 5. Train ensemble and predict keystrokes
    models = train_ensemble(video_path, typing_finger_data, keystroke_finger_data, all_peak_indices)
    inference_ensemble(models, video_path, data_path, typing_finger_data, keystroke_finger_data)
    all_predicted_keystrokes = load_predicted_keystrokes(data_path)
	
    # 6. Create per-key video probabilities for all keys
    all_video_probs = create_video_keystroke_probs(data_path, typing_finger_data, all_predicted_keystrokes, view, distance, keyboard_type, gaussian_sigma_const)

    # 7. Perform post-processing to handle backspace presses
    all_predicted_keystrokes, all_video_probs = handle_backspace(all_predicted_keystrokes, all_video_probs, post_process)

    # 8. Compute password rank with video and a-priori probabilities
    compute_password_rank(data_path, all_predicted_keystrokes, all_video_probs, password, aprior_path,
                          pesrank_trianed_path, esrank_b, esrank_gamma, keyboard_type)
