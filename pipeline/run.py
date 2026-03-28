import os
from pipeline.keyboard_tracker import track_smartphone
from pipeline.keystroke_classifier import train_ensemble, inference_ensemble, load_predicted_keystrokes
from pipeline.rank_password import compute_password_rank, test_aprior_password
from pipeline.hand_tracking import collect_finger_data
from pipeline.finger_tracking import track_fingers
from pipeline.touch_estimator import estimate_touch_points, load_touch_data
from pipeline.video_keystroke_probs import process_predicted_keystrokes
from pipeline.aprior_password_probs import PasswordProbDistribution


VIDEO_PATH = "../videos/phone_tests/p1_samsung_com16_#100Mildoller$!!_cropped.mp4"
DATA_DIR = "data"
PASSWORD = "#100Mildoller$!!"
NUM_HANDS = 2
FINGERTIPS = ["thumb"]
NUMBER_OF_FINGERTIPS = NUM_HANDS * len(FINGERTIPS)
MEDIAPIPE_PATH = "../utils/hand_landmarker.task"
SAM3_PATH = "sam3.pt"
APRIOR_PATH = "../utils/a_prior_probs/aprior_probs_data_weakpass_4.pkl"
PESRANK_TRAINED_PATH = "D:\School\TAU_masters\Thesis\Datasets\PESrank"
ESRANK_B = 14
ESRANK_GAMMA = 1.09
DISTANCE = "close"  # close, far, very far
VIEW = "front"  # front, side, angle
KEYBOARD_TYPE = "gboard"  # gboard, apple, samsung
POST_PROCESS = False
USE_SAM_PTS = True
USE_MEDIAPIPE_BACKBONE = True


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


def run_multi_pipeline():
    videos = ["com8_Myspace0_cropped", "com9_Free2play_cropped", "com10_Junglelov3_cropped", "com11_Supording00_cropped",
              "com12_Apocaliptic4_cropped", "com13_MatrixGamer07_cropped", "com14_1Word1password_cropped", "com15_Romeo&Juliet101_cropped", "com16_#100Mildoller$!!_cropped",
              "gen8_9pkE!Bsy_cropped", "gen9_bSYjpP6i__cropped", "gen10_@2tfb6XjhR_cropped",
              "gen11_yA#4a_SaZUx_cropped", "gen12_Py&$DGa3qWb6_cropped",
              "gen13_pZa$r59nPaBS5_cropped", "gen14_6Y_ttY9vybK8Pf_cropped", "gen15_7p5whefTpJ5_6&b_cropped",
              "gen16_iLaE%!H&2wnoAtA!_cropped"]
    passwords = ["Myspace0", "Free2play", "Junglelov3", "Supording00", "Apocaliptic4", "MatrixGamer07", "1Word1password", "Romeo&Juliet101", "#100Mildoller$!!",
                 "9pkE!Bsy", "bSYjpP6i*", "@2tfb6XjhR", "yA#4a*SaZUx", "Py&$DGa3qWb6",
                 "pZa$r59nPaBS5", "6Y*ttY9vybK8Pf", "7p5whefTpJ5*6&b", "iLaE%!H&2wnoAtA!"]

    users = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15"]
    full_path = "../videos/all_passwords/"
    #users = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15","p16"]
    #videos = ["com10_1Piece4You_cropped", "1backspace_1Piecez4You_cropped", "2backspace_1Piece4xzYou_cropped"]
    #full_path = "../videos/backspace_tests/"
    for user in users:
        for video, password in zip(videos, passwords):
            video_path = full_path + user + "_" + video + ".mp4"
            password = "1Piece4You"
            print(f"\n****Processing video {video_path}****")
            run_pipeline(video_path, password, DATA_DIR, NUM_HANDS, FINGERTIPS, NUMBER_OF_FINGERTIPS,
                         MEDIAPIPE_PATH, SAM3_PATH, APRIOR_PATH, PESRANK_TRAINED_PATH, ESRANK_B, ESRANK_GAMMA,
                         DISTANCE, VIEW, KEYBOARD_TYPE, POST_PROCESS, USE_SAM_PTS, USE_MEDIAPIPE_BACKBONE)


def run_multi_pipeline_scenario():
    #scenarios = ["0.8m", "1.8m", "2.4m", "3m"]
    scenarios = ["10cm", "30cm", "50cm", "70cm", "90cm"]
    #scenarios = ["0deg", "45deg", "90deg"]
    password = "@2tfb6XjhR"
    users = ["p0", "p1"]
    num_version = 8
    full_path = "../videos/height_tests/"
    for scenario in scenarios:
        for user in users:
            for i in range(1, num_version+1):
                ver = "ver" + str(i)
                video_path = full_path + user + "_" + scenario + "_" + password + "_" + ver + "_cropped.mp4"
                print(f"\n****Processing video {video_path}****")
                run_pipeline(video_path, password, DATA_DIR, NUM_HANDS, FINGERTIPS, NUMBER_OF_FINGERTIPS,
                             MEDIAPIPE_PATH, SAM3_PATH, APRIOR_PATH, PESRANK_TRAINED_PATH, ESRANK_B, ESRANK_GAMMA,
                             DISTANCE, VIEW, KEYBOARD_TYPE, POST_PROCESS, USE_SAM_PTS, USE_MEDIAPIPE_BACKBONE)


def run_multi_pipeline_phones():
    videos = ["com8_Myspace0_cropped", "com9_Free2play_cropped", "com10_Junglelov3_cropped", "com11_Supording00_cropped",
              "com12_Apocaliptic4_cropped", "com13_MatrixGamer07_cropped", "com14_1Word1password_cropped", "com15_Romeo&Juliet101_cropped", "com16_#100Mildoller$!!_cropped",
              "gen8_9pkE!Bsy_cropped", "gen9_bSYjpP6i__cropped", "gen10_@2tfb6XjhR_cropped",
              "gen11_yA#4a_SaZUx_cropped", "gen12_Py&$DGa3qWb6_cropped",
              "gen13_pZa$r59nPaBS5_cropped", "gen14_6Y_ttY9vybK8Pf_cropped", "gen15_7p5whefTpJ5_6&b_cropped",
              "gen16_iLaE%!H&2wnoAtA!_cropped"]
    passwords = ["Myspace0", "Free2play", "Junglelov3", "Supording00", "Apocaliptic4", "MatrixGamer07", "1Word1password", "Romeo&Juliet101", "#100Mildoller$!!",
                 "9pkE!Bsy", "bSYjpP6i*", "@2tfb6XjhR", "yA#4a*SaZUx", "Py&$DGa3qWb6",
                 "pZa$r59nPaBS5", "6Y*ttY9vybK8Pf", "7p5whefTpJ5*6&b", "iLaE%!H&2wnoAtA!"]
    users = ["p0", "p1"]
    phones = ["pixel", "iphone", "samsung"]
    keyboards = ["gboard", "apple", "samsung"]
    aprior_dir = "../utils/a_prior_probs/"
    aprior_files = ["aprior_probs_data_weakpass_4.pkl", "aprior_probs_data_weakpass_4.pkl", "aprior_probs_data_weakpass_4_samsung.pkl"]
    full_path = "../videos/phone_tests/"
    for user in users:
        for phone, keyboard_type, aprior_file in zip(phones, keyboards, aprior_files):
            aprior_path = aprior_dir + aprior_file
            for video, password in zip(videos, passwords):
                video_path = full_path + user + "_" + phone + "_" + video + ".mp4"
                print(f"\n****Processing video {video_path}****")
                run_pipeline(video_path, password, DATA_DIR, NUM_HANDS, FINGERTIPS, NUMBER_OF_FINGERTIPS,
                             MEDIAPIPE_PATH, SAM3_PATH, aprior_path, PESRANK_TRAINED_PATH, ESRANK_B, ESRANK_GAMMA,
                             DISTANCE, VIEW, keyboard_type, POST_PROCESS, USE_SAM_PTS, USE_MEDIAPIPE_BACKBONE)


if __name__ == '__main__':
    #run_multi_pipeline()
    #run_multi_pipeline_scenario()
    #run_multi_pipeline_phones()
    # run_pipeline(VIDEO_PATH, PASSWORD, DATA_DIR, NUM_HANDS, FINGERTIPS, NUMBER_OF_FINGERTIPS,
    #              MEDIAPIPE_PATH, SAM3_PATH, APRIOR_PATH, PESRANK_TRAINED_PATH, ESRANK_B, ESRANK_GAMMA,
    #              DISTANCE, VIEW, KEYBOARD_TYPE, POST_PROCESS, USE_SAM_PTS, USE_MEDIAPIPE_BACKBONE)
    test_aprior_password(PASSWORD, APRIOR_PATH, ESRANK_B, ESRANK_GAMMA, KEYBOARD_TYPE)