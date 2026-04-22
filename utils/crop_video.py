import cv2
import mediapipe as mp
import numpy as np


selected_point = None
scale_factor = 1.0

# Maximum display size (adjust as needed)
DISPLAY_MAX_WIDTH = 1200
DISPLAY_MAX_HEIGHT = 800

def mouse_callback(event, x, y, flags, param):
    global selected_point, scale_factor
    if event == cv2.EVENT_LBUTTONDOWN:
        orig_x = int(x / scale_factor)
        orig_y = int(y / scale_factor)
        selected_point = (orig_x, orig_y)
        print(f"Selected point (original coords): {selected_point}")

def resize_for_display(frame):
    global scale_factor

    h, w = frame.shape[:2]
    scale_w = DISPLAY_MAX_WIDTH / w
    scale_h = DISPLAY_MAX_HEIGHT / h
    scale_factor = min(scale_w, scale_h, 1.0)

    new_w = int(w * scale_factor)
    new_h = int(h * scale_factor)

    resized = cv2.resize(frame, (new_w, new_h))
    return resized

def crop_video_around_point(input_path, crop_width, crop_height):
    global selected_point

    suffix = ".mp4"
    before_suffix = input_path[:-len(suffix)]
    output_path = before_suffix + "_cropped" + suffix

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Could not read first frame.")
        return

    display_frame = resize_for_display(first_frame)

    cv2.namedWindow("Select Crop Center", cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        "Select Crop Center",
        display_frame.shape[1],
        display_frame.shape[0]
    )
    cv2.setMouseCallback("Select Crop Center", mouse_callback)

    print("Left-click to select crop center, press 'q' to confirm.")

    while True:
        display = display_frame.copy()

        if selected_point is not None:
            x, y = selected_point
            dx, dy = int(x * scale_factor), int(y * scale_factor)

            cv2.circle(display, (dx, dy), 6, (0, 255, 0), -1)
            cv2.rectangle(
                display,
                (dx - int(crop_width * scale_factor) // 2,
                 dy - int(crop_height * scale_factor) // 2),
                (dx + int(crop_width * scale_factor) // 2,
                 dy + int(crop_height * scale_factor) // 2),
                (0, 255, 0), 2
            )

        cv2.imshow("Select Crop Center", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyWindow("Select Crop Center")

    if selected_point is None:
        print("No point selected. Exiting.")
        cap.release()
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        output_path, fourcc, fps, (crop_width, crop_height)
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cx, cy = selected_point

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        x1 = max(cx - crop_width // 2, 0)
        y1 = max(cy - crop_height // 2, 0)
        x2 = min(x1 + crop_width, orig_width)
        y2 = min(y1 + crop_height, orig_height)

        cropped = frame[y1:y2, x1:x2]

        if cropped.shape[0] != crop_height or cropped.shape[1] != crop_width:
            cropped = cv2.copyMakeBorder(
                cropped,
                0, crop_height - cropped.shape[0],
                0, crop_width - cropped.shape[1],
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

        out.write(cropped)

    cap.release()
    out.release()
    print("Saved cropped video to:", output_path)


def find_anchor_point(video_path, max_scan_frames=150):
    """
    Pass 1: Scans the beginning of the video to find the best cropping center.
    Hierarchy: 2 hands > 1 hand > lower-center of frame.
    """
    mp_hands = mp.solutions.hands
    
    cap = cv2.VideoCapture(video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    first_single_hand_pt = None
    fallback_pt = (frame_width // 2, int(frame_height * 0.75)) # Lower-center fallback
    anchor_pt = None

    with mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

        frame_count = 0
        while cap.isOpened() and frame_count < max_scan_frames:
            ret, frame = cap.read()
            if not ret: break
            
            frame_count += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                thumb_coords = []
                for hand_landmarks in results.multi_hand_landmarks:
                    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                    x = int(thumb_tip.x * frame_width)
                    y = int(thumb_tip.y * frame_height)
                    thumb_coords.append((x, y))

                # Condition 1: Both hands detected -> Calculate midpoint and immediately break
                if len(thumb_coords) == 2:
                    cx = (thumb_coords[0][0] + thumb_coords[1][0]) // 2
                    cy = (thumb_coords[0][1] + thumb_coords[1][1]) // 2
                    anchor_pt = (cx, cy)
                    print(f"Anchor found: 2 Hands at frame {frame_count}. Center: {anchor_pt}")
                    break
                
                # Condition 2: Single hand detected -> Save it, but keep searching for 2 hands
                elif len(thumb_coords) == 1 and first_single_hand_pt is None:
                    first_single_hand_pt = thumb_coords[0]

    cap.release()

    # Resolution Logic based on scan results
    if anchor_pt is not None:
        return anchor_pt
    elif first_single_hand_pt is not None:
        print(f"Anchor found: 1 Hand only. Center: {first_single_hand_pt}")
        return first_single_hand_pt
    else:
        print(f"Anchor not found. Using fallback center: {fallback_pt}")
        return fallback_pt


def process_video(input_path, output_path, crop_width=644, crop_height=644):
    # Pass 1: Find the best lock point
    print("Starting Pass 1: Scanning for anchor point...")
    anchor_x, anchor_y = find_anchor_point(input_path, max_scan_frames=150)
    
    # Pass 2: Crop the video using the locked point
    print("Starting Pass 2: Cropping video...")
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (crop_width, crop_height))

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # Crop safely around our locked anchor point
        x1 = max(anchor_x - crop_width // 2, 0)
        y1 = max(anchor_y - crop_height // 2, 0)
        x2 = min(x1 + crop_width, orig_width)
        y2 = min(y1 + crop_height, orig_height)

        cropped = frame[y1:y2, x1:x2]

        if cropped.shape[0] != crop_height or cropped.shape[1] != crop_width:
            cropped = cv2.copyMakeBorder(
                cropped,
                0, crop_height - cropped.shape[0],
                0, crop_width - cropped.shape[1],
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

        out.write(cropped)
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Processing complete. Video saved to {output_path}")

# Example usage
process_video("video_path.mp4", "test_cropped_auto.mp4", crop_width=644, crop_height=644)