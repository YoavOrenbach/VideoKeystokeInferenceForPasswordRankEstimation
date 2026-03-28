import os
from pipeline.keyboard_tracker import track_smartphone
from pipeline.keystroke_classifier import train_ensemble, inference_ensemble, load_predicted_keystrokes
from pipeline.rank_password import compute_password_rank, test_aprior_password
from pipeline.hand_tracking import collect_finger_data
from pipeline.finger_tracking import track_fingers
from pipeline.touch_estimator import estimate_touch_points, load_touch_data
from pipeline.video_keystroke_probs import process_predicted_keystrokes


def run_pipeline(video_path, password, data_dir, num_hands, fingertips, num_fingertips,
                 mediapipe_model_path, sam3_model_path, aprior_path, pesrank_trianed_path, esrank_b, esrank_gamma,
                 distance, view, keyboard_type, post_process, use_sam_pts, use_mediapipe_backbone):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    parent_dir_name = os.path.basename(os.path.dirname(video_path))
    data_path = os.path.join(data_dir, parent_dir_name, video_name)
    os.makedirs(data_path, exist_ok=True)

    # 1. Track smartphone corners:
    track_smartphone(video_path, data_path, view=view, distance=distance, use_sam3=True, sam3_model_path=sam3_model_path)

    # 2. Track fingers with MediaPipe to guide segmentation
    collect_finger_data(video_path, data_path, fingertips, num_hands, mediapipe_model_path)

    # 3. Track fingers using SAM3 segmentation and custom finger tracking
    track_fingers(video_path, data_path, fingertips, num_fingertips, view, distance, sam3_model_path, use_mediapipe_backbone)

    # 4. Estimate touch points
    estimate_touch_points(video_path, data_path, num_fingertips, view, use_sam_pts)
    typing_finger_data, keystroke_finger_data, all_peak_indices = load_touch_data(data_path)

    # 5. Train keystroke classifier
    models = train_ensemble(video_path, typing_finger_data, keystroke_finger_data, all_peak_indices)

    # 6. Predict keystrokes
    inference_ensemble(models, video_path, data_path, typing_finger_data, keystroke_finger_data)
    all_predicted_keystrokes = load_predicted_keystrokes(data_path)

    # 7. Perform post-processing to handle backspace presses
    all_predicted_keystrokes = process_predicted_keystrokes(data_path, typing_finger_data, all_predicted_keystrokes, post_processing=post_process)

    # 8. Compute password rank with video probabilities
    compute_password_rank(typing_finger_data, all_predicted_keystrokes, password, aprior_path,
                          pesrank_trianed_path, esrank_b, esrank_gamma, data_path, view, distance, keyboard_type)
