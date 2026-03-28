import torch
import argparse
from pipeline.aprior_password_probs import PasswordProbDistribution
from pipeline.run import run_pipeline


def check_cuda():
    # Run in terminal: pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    print(f"Is CUDA supported by this system?{torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")

    # Storing ID of current CUDA device
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")

    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline configuration")

    parser.add_argument("--video-path", type=str, default="videos/example/p0_com10_1Piece4You_cropped.mp4", help="Path to the input video")
    parser.add_argument("--password", type=str, default="1Piece4You", help="Password")
    parser.add_argument("--data-dir", type=str, default="pipeline/data", help="Directory for data output")
    parser.add_argument("--num-hands", type=int, default=1, help="Number of hands to track")
    parser.add_argument("--fingertips", type=str, nargs="+", default=["index"], choices=["thumb", "index", "middle", "ring", "pinky"], help="List of fingertips to track")
    parser.add_argument("--mediapipe-model-path", type=str, default="utils/hand_landmarker.task", help="Path to mediapipe model")
    parser.add_argument("--sam3-model-path", type=str, default="pipeline/sam3.pt", help="Path to SAM3 model")
    parser.add_argument("--aprior-path", type=str, default="utils/a_prior_probs/aprior_probs_data_weakpass_4.pkl", help="Path to aprior probability distribution")
    parser.add_argument("--pesrank-trianed-path", type=str, default="D:\School\TAU_masters\Thesis\Datasets\PESrank", help="Path to trained pesrank model")
    parser.add_argument("--esrank-b", type=int, default=14, help="B in Esrank algorithm")
    parser.add_argument("--esrank-gamma", type=float, default=1.09, help="Gamma in Esrank algorithm")
    parser.add_argument("--distance", type=str, default="close", choices=["close", "far", "very far"], help="Distance setting")
    parser.add_argument("--view", type=str, default="front", choices=["front", "side", "angle"], help="Camera view angle")
    parser.add_argument("--keyboard-type", type=str, default="gboard", choices=["gboard", "apple", "samsung"], help="Keyboard type")
    parser.add_argument("--post-process", action="store_true", default=True, help="Enable post-processing")
    parser.add_argument("--use-sam-pts", action="store_true", default=True, help="Use SAM points (not mediapipe points)")
    parser.add_argument("--use-mediapipe-backbone", action="store_true", default=True, help="Use MediaPipe backbone instead of only sam")

    return parser.parse_args()


def main():
    args = parse_args()
    num_fingertips = args.num_hands * len(args.fingertips)
    run_pipeline(args.video_path, args.password, args.data_dir, args.num_hands, args.fingertips, num_fingertips,
                 args.mediapipe_model_path, args.sam3_model_path, args.aprior_path, args.pesrank_trianed_path, args.esrank_b, args.esrank_gamma,
                 args.distance, args.view, args.keyboard_type, args.post_process, args.use_sam_pts, args.use_mediapipe_backbone)


if __name__ == '__main__':
    main()
