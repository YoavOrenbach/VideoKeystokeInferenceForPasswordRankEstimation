"""
hand_tracking.py
----------------
Collects per-frame fingertip positions using MediaPipe with optical flow fallback.

For each video frame, the MediaPipe Hand Landmarker detects the requested
fingertip landmarks. When detection fails, Lucas-Kanade optical flow propagates
the last known positions for up to MAX_OPTICAL_FLOW_FRAMES frames. When two
hands are close together (overlapping), only the higher-confidence detection
is kept. Results are saved as a per-frame dict of (x, y) coordinates and used
as a backbone for the SAM3 finger segmentation stage.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
from scipy.spatial.distance import cdist
from collections import defaultdict

# ========== CONFIG ==========
LANDMARKS_MAP = {
    "thumb": mp.solutions.hands.HandLandmark.THUMB_TIP,
    "index": mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP,
    "middle": mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP,
    "ring": mp.solutions.hands.HandLandmark.RING_FINGER_TIP,
    "pinky": mp.solutions.hands.HandLandmark.PINKY_TIP
}

TRAIN_RATIO = 0.8

# MediaPipe Task API settings
MIN_DETECTION_CONFIDENCE = 0.5
MIN_PRESENCE_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

# Optical flow settings
MAX_OPTICAL_FLOW_FRAMES = 100  # Max frames to track without MediaPipe detection
# Proximity matching settings
OVERLAP_THRESHOLD = 25.0  # Pixels - if hands closer than this, they're overlapping
# ============================
class HandTracker:
    """
    Tracks a single hand across video frames.

    Maintains the last detected fingertip positions and a grayscale frame
    reference for optical flow. On frames where MediaPipe fails, Lucas-Kanade
    optical flow predicts the new positions. After processing the full video,
    call fill_none_values() to interpolate any remaining gaps.
    """

    def __init__(self, tracker_id, num_fingers):
        self.tracker_id = tracker_id  # 0 or 1
        self.last_mediapipe_points = None
        self.last_gray_frame = None
        self.frames_since_detection = 0
        self.num_fingers = num_fingers
        self.finger_points = [[] for _ in range(num_fingers)]

    def get_centroid(self):
        """Get centroid of last known points."""
        if self.last_mediapipe_points is None:
            return None
        points = self.last_mediapipe_points.reshape(-1, 2)
        return np.mean(points, axis=0)

    def update_mediapipe(self, points, gray_frame):
        """Update with MediaPipe detection."""
        self.last_mediapipe_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        self.last_gray_frame = gray_frame
        self.frames_since_detection = 0
        for i, point in enumerate(points):
            self.finger_points[i].append(point)

    def predict_optical_flow(self, curr_gray):
        """Predict hand position using optical flow."""
        if self.last_mediapipe_points is None or self.last_gray_frame is None:
            for i in range(self.num_fingers):
                self.finger_points[i].append(None)
            return None

        if self.frames_since_detection >= MAX_OPTICAL_FLOW_FRAMES:
            for i in range(self.num_fingers):
                self.finger_points[i].append(None)
            return None

        # Lucas-Kanade optical flow
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        new_points, status, error = cv2.calcOpticalFlowPyrLK(self.last_gray_frame, curr_gray, self.last_mediapipe_points, None, **lk_params)

        if new_points is not None and status is not None:
            good_points = new_points[status.flatten() == 1]
            if len(good_points) == len(self.last_mediapipe_points):
                # Update for next optical flow prediction
                self.last_mediapipe_points = good_points.reshape(-1, 1, 2)
                self.last_gray_frame = curr_gray
                self.frames_since_detection += 1
                points = good_points.reshape(-1, 2).tolist()
                for i, point in enumerate(points):
                    self.finger_points[i].append(point)
                return points

        for i in range(self.num_fingers):
            self.finger_points[i].append(None)
        return None

    def has_tracking(self):
        """Check if tracker has valid tracking data."""
        return self.last_mediapipe_points is not None

    def fill_none_values(self):
        """
        Fills None values in a list of points:
        - Leading Nones: filled with first valid point
        - Trailing Nones: filled with last valid point
        - Middle Nones: filled with linear interpolation

        Args:
            points: List of (x,y) tuples or None values

        Returns:
            List with all None values filled
        """
        for finger_idx, points in enumerate(self.finger_points):
            if not points:
                continue

            # Find first and last valid (non-None) indices
            valid_indices = [i for i, p in enumerate(points) if p is not None]

            if not valid_indices:
                # All None - can't fill
                continue

            first_valid_idx = valid_indices[0]
            last_valid_idx = valid_indices[-1]

            filled_points = points.copy()

            # 1. Fill leading Nones with first valid point
            first_valid_point = points[first_valid_idx]
            for i in range(first_valid_idx):
                filled_points[i] = first_valid_point

            # 2. Fill trailing Nones with last valid point
            last_valid_point = points[last_valid_idx]
            for i in range(last_valid_idx + 1, len(points)):
                filled_points[i] = last_valid_point

            # 3. Fill middle Nones with interpolation
            for i in range(first_valid_idx, last_valid_idx + 1):
                if filled_points[i] is None:
                    # Find previous valid point
                    prev_idx = i - 1
                    while prev_idx >= 0 and filled_points[prev_idx] is None:
                        prev_idx -= 1

                    # Find next valid point
                    next_idx = i + 1
                    while next_idx < len(filled_points) and filled_points[next_idx] is None:
                        next_idx += 1

                    # Interpolate
                    prev_point = filled_points[prev_idx]
                    next_point = filled_points[next_idx]

                    gap = next_idx - prev_idx
                    offset = i - prev_idx
                    t = offset / gap

                    interp_x = prev_point[0] + t * (next_point[0] - prev_point[0])
                    interp_y = prev_point[1] + t * (next_point[1] - prev_point[1])

                    filled_points[i] = (interp_x, interp_y)

            self.finger_points[finger_idx] = filled_points

def extract_hands_with_confidence(detection_result, frame_shape, desired_landmarks):
    """
    Extract fingertip coordinates per hand from MediaPipe with confidence scores.

    Args:
        detection_result: HandLandmarkerResult from MediaPipe
        frame_shape: (height, width) of the frame
        desired_landmarks: List of landmark indices to extract

    Returns:
        List of dicts with 'points', 'confidence', and 'label' keys
    """
    hands_data = []
    h, w = frame_shape[:2]

    if detection_result.hand_landmarks and detection_result.handedness:
        for hand_landmarks, handedness in zip(
                detection_result.hand_landmarks,
                detection_result.handedness
        ):
            points = []
            for lm_idx in desired_landmarks:
                landmark = hand_landmarks[lm_idx]
                x = landmark.x * w
                y = landmark.y * h
                points.append([x, y])

            hands_data.append({
                'points': points,
                'confidence': handedness[0].score,
                'label': handedness[0].category_name
            })

    return hands_data


def compute_hand_distance(points1, points2):
    """
    Compute average distance between two sets of points.

    Args:
        points1: List of [x, y] coordinates
        points2: List of [x, y] coordinates

    Returns:
        Average distance between corresponding points
    """
    if len(points1) != len(points2):
        return float('inf')

    distances = cdist(points1, points2, metric='euclidean')
    # Use minimum distance for each point (handles potential order differences)
    return np.mean(np.min(distances, axis=1))


def check_hands_overlap(hand1_points, hand2_points, threshold=OVERLAP_THRESHOLD):
    """
    Check if two hands overlap based on their fingertip positions.

    Args:
        hand1_points: List of [x, y] coordinates for hand 1
        hand2_points: List of [x, y] coordinates for hand 2
        threshold: Distance threshold for considering hands as overlapping

    Returns:
        Boolean indicating if hands overlap
    """
    distance = compute_hand_distance(hand1_points, hand2_points)
    return distance < threshold


def match_detections_to_trackers(mediapipe_hands, trackers):
    """
    Match MediaPipe detections to existing trackers using proximity.

    Args:
        mediapipe_hands: List of dicts with MediaPipe detection data
        trackers: List of HandTracker objects

    Returns:
        List of (tracker_idx, hand_data) tuples for matched pairs
        List of unmatched hand_data dicts
    """
    if len(mediapipe_hands) == 0:
        return [], []

    # Get trackers with active tracking
    active_trackers = [(i, t) for i, t in enumerate(trackers) if t.has_tracking()]

    if len(active_trackers) == 0:
        # No active trackers, return all as unmatched
        return [], mediapipe_hands

    # Compute distance matrix
    num_hands = len(mediapipe_hands)
    num_trackers = len(active_trackers)

    distance_matrix = np.zeros((num_hands, num_trackers))

    for i, hand_data in enumerate(mediapipe_hands):
        hand_centroid = np.mean(hand_data['points'], axis=0)
        for j, (tracker_idx, tracker) in enumerate(active_trackers):
            tracker_centroid = tracker.get_centroid()
            if tracker_centroid is not None:
                distance_matrix[i, j] = np.linalg.norm(hand_centroid - tracker_centroid)
            else:
                distance_matrix[i, j] = float('inf')

    # Greedy matching: assign closest pairs
    matches = []
    unmatched_hands = []
    matched_hand_indices = set()
    matched_tracker_indices = set()

    # Sort by distance and match greedily
    flat_indices = np.argsort(distance_matrix.ravel())

    for flat_idx in flat_indices:
        hand_idx = flat_idx // num_trackers
        tracker_pos = flat_idx % num_trackers

        if hand_idx not in matched_hand_indices and tracker_pos not in matched_tracker_indices:
            tracker_idx = active_trackers[tracker_pos][0]
            matches.append((tracker_idx, mediapipe_hands[hand_idx]))
            matched_hand_indices.add(hand_idx)
            matched_tracker_indices.add(tracker_pos)

            if len(matches) == min(num_hands, num_trackers):
                break

    # Collect unmatched hands
    for i, hand_data in enumerate(mediapipe_hands):
        if i not in matched_hand_indices:
            unmatched_hands.append(hand_data)

    return matches, unmatched_hands


def get_desired_landmarks(fingertips):
    """
    Convert finger name strings to MediaPipe HandLandmark indices.

    Args:
        fingertips: List of finger name strings, e.g. ["thumb", "index"].

    Returns:
        List of mp.solutions.hands.HandLandmark enum values.
    """
    landmarks = []
    for fingertip in fingertips:
        if fingertip in LANDMARKS_MAP:
            landmarks.append(LANDMARKS_MAP[fingertip])
    return landmarks


def collect_finger_data(video_path, data_path, fingertips, num_hands, mediapipe_model_path="hand_landmarker.task"):
    """
    Run MediaPipe hand tracking on a video and save per-frame fingertip positions.

    Processes the video frame by frame using MediaPipe HandLandmarker in VIDEO
    mode. Each detected hand is matched to a persistent HandTracker by proximity
    (greedy nearest-neighbour). When detection fails, optical flow bridges the
    gap up to MAX_OPTICAL_FLOW_FRAMES frames. Overlapping hands (closer than
    OVERLAP_THRESHOLD pixels) are deduplicated by keeping the higher-confidence
    detection.

    Results are saved to <data_path>/finger_data/mediapipe_points_by_frame.pkl
    as a dict mapping frame_index → list of (x, y) coordinates (one per tracked
    fingertip, ordered by tracker slot).

    Args:
        video_path: Path to the input video file.
        data_path: Root directory for this video's output data.
        fingertips: List of finger names to track, e.g. ["thumb"].
        num_hands: Number of hands expected in the video (typically 1 or 2).
        mediapipe_model_path: Path to the MediaPipe hand_landmarker.task model file.
    """
    # Open video
    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Couldn't read video")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {fps}")
    print(f"Frame size: {first_frame.shape[1]}x{first_frame.shape[0]}")
    print(f"Total frames: {total_frames}")

    # Initialize MediaPipe Task API
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=mediapipe_model_path) if mediapipe_model_path else BaseOptions(),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    )

    # Reset video to beginning
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Initialize trackers (NUM_HANDS trackers)
    trackers = [HandTracker(i, len(fingertips)) for i in range(num_hands)]
    desired_landmarks = get_desired_landmarks(fingertips)

    frame_idx = 0
    stats = {
        "total_frames": 0,
        "both_hands_mediapipe": 0,
        "one_hand_mediapipe": 0,
        "both_hands_optical_flow": 0,
        "mixed_tracking": 0,
        "overlap_discards": 0,
        "proximity_matches": 0,
        "new_hand_initializations": 0,
        "no_hands": 0
    }

    tracker_stats = [{"mediapipe": 0, "optical_flow": 0, "lost": 0} for _ in range(num_hands)]

    print("\n" + "=" * 60)
    print("Processing video frames...")
    print("=" * 60)
    print(f"Tracking landmarks: {desired_landmarks}")
    print(f"Max optical flow frames: {MAX_OPTICAL_FLOW_FRAMES}")
    print(f"Overlap threshold: {OVERLAP_THRESHOLD} pixels")
    print(f"Strategy: Proximity-based matching with per-hand optical flow")
    print("=" * 60 + "\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB and grayscale
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(frame_idx * (1000 / fps))

            # Detect hand landmarks
            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # Extract hands with confidence
            mediapipe_hands = extract_hands_with_confidence(
                detection_result, frame.shape, desired_landmarks
            )

            # Check for overlapping hands and discard lower confidence one
            activate_overlap = True
            if num_hands == 2 and activate_overlap and len(mediapipe_hands) == 2:
                if check_hands_overlap(mediapipe_hands[0]['points'], mediapipe_hands[1]['points']):
                    # Keep only the higher confidence hand
                    if mediapipe_hands[0]['confidence'] >= mediapipe_hands[1]['confidence']:
                        mediapipe_hands = [mediapipe_hands[0]]
                    else:
                        mediapipe_hands = [mediapipe_hands[1]]
                    stats["overlap_discards"] += 1
            elif num_hands == 1 and len(mediapipe_hands) == 2:
                if mediapipe_hands[0]['confidence'] >= mediapipe_hands[1]['confidence']:
                    mediapipe_hands = [mediapipe_hands[0]]
                else:
                    mediapipe_hands = [mediapipe_hands[1]]
                stats["overlap_discards"] += 1

            # Match detections to trackers
            matches, unmatched_hands = match_detections_to_trackers(mediapipe_hands, trackers)

            if matches:
                stats["proximity_matches"] += len(matches)

            # Update matched trackers
            tracker_updated = [False] * num_hands
            for tracker_idx, hand_data in matches:
                trackers[tracker_idx].update_mediapipe(hand_data['points'], gray_frame)
                tracker_updated[tracker_idx] = True

            # Initialize unmatched hands to available trackers
            for hand_data in unmatched_hands:
                for i, tracker in enumerate(trackers):
                    if not tracker_updated[i] and not tracker.has_tracking():
                        trackers[i].update_mediapipe(hand_data['points'], gray_frame)
                        tracker_updated[i] = True
                        stats["new_hand_initializations"] += 1
                        break

            # Collect all points from trackers
            all_points = []
            tracking_methods = []

            for i, tracker in enumerate(trackers):
                if tracker_updated[i]:
                    # MediaPipe detection
                    points = tracker.last_mediapipe_points.reshape(-1, 2).tolist()
                    all_points.extend(points)
                    tracking_methods.append("mediapipe")
                    tracker_stats[i]["mediapipe"] += 1
                else:
                    # Try optical flow
                    points = tracker.predict_optical_flow(gray_frame)
                    if points is not None:
                        all_points.extend(points)
                        tracking_methods.append("optical_flow")
                        tracker_stats[i]["optical_flow"] += 1
                    else:
                        tracking_methods.append("lost")
                        tracker_stats[i]["lost"] += 1

            # Update statistics
            stats["total_frames"] += 1
            num_mediapipe = tracking_methods.count("mediapipe")
            num_optical = tracking_methods.count("optical_flow")

            if num_mediapipe == 2:
                stats["both_hands_mediapipe"] += 1
            elif num_mediapipe == 1 and num_optical == 0:
                stats["one_hand_mediapipe"] += 1
            elif num_mediapipe == 0 and num_optical == 2:
                stats["both_hands_optical_flow"] += 1
            elif num_mediapipe == 1 and num_optical == 1:
                stats["mixed_tracking"] += 1
            elif num_mediapipe == 0 and num_optical == 0:
                stats["no_hands"] += 1

            frame_idx += 1

            # Progress update
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames...")

            view_frame = frame.copy()
            if all_points is not None:
                for idx, pt in enumerate(all_points):
                    if pt is not None:
                        cx, cy = int(pt[0]), int(pt[1])
                        # Draw specific colors for specific fingers to verify consistency
                        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
                        color = colors[idx % len(colors)]

                        cv2.circle(view_frame, (cx, cy), 5, color, -1)
                        cv2.putText(view_frame, f"{idx}", (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("MediaPipe Optical Flow", view_frame)
            if cv2.waitKey(1) == 27: break

    cap.release()
    cv2.destroyAllWindows()

    # Summary
    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nOverall Statistics:")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Both hands (MediaPipe): {stats['both_hands_mediapipe']} ({stats['both_hands_mediapipe'] / stats['total_frames'] * 100:.1f}%)")
    print(f"  One hand (MediaPipe): {stats['one_hand_mediapipe']} ({stats['one_hand_mediapipe'] / stats['total_frames'] * 100:.1f}%)")
    print(f"  Both hands (Optical Flow): {stats['both_hands_optical_flow']} ({stats['both_hands_optical_flow'] / stats['total_frames'] * 100:.1f}%)")
    print(f"  Mixed (1 MediaPipe + 1 Optical Flow): {stats['mixed_tracking']} ({stats['mixed_tracking'] / stats['total_frames'] * 100:.1f}%)")
    print(f"  No hands detected: {stats['no_hands']} ({stats['no_hands'] / stats['total_frames'] * 100:.1f}%)")

    print(f"\nProximity Matching Statistics:")
    print(f"  Successful proximity matches: {stats['proximity_matches']}")
    print(f"  New hand initializations: {stats['new_hand_initializations']}")
    print(f"  Overlapping hands discarded: {stats['overlap_discards']}")

    print(f"\nPer-Tracker Statistics:")
    for i in range(num_hands):
        total = sum(tracker_stats[i].values())
        if total > 0:
            print(f"  Tracker {i}:")
            print(f"    MediaPipe: {tracker_stats[i]['mediapipe']} ({tracker_stats[i]['mediapipe'] / total * 100:.1f}%)")
            print(f"    Optical Flow: {tracker_stats[i]['optical_flow']} ({tracker_stats[i]['optical_flow'] / total * 100:.1f}%)")
            print(f"    Lost: {tracker_stats[i]['lost']} ({tracker_stats[i]['lost'] / total * 100:.1f}%)")

    for tracker in trackers:
        tracker.fill_none_values()

    mediapipe_points_by_frame = defaultdict(list)
    for frame_idx in range(total_frames):
        for tracker in trackers:
            for finger_idx in range(tracker.num_fingers):
                point = tracker.finger_points[finger_idx][frame_idx]
                mediapipe_points_by_frame[frame_idx].append(point)
    FINGER_DATA_DIR = "finger_data"
    output_dir = os.path.join(data_path, FINGER_DATA_DIR)
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/mediapipe_points_by_frame.pkl', 'wb') as f:
        pickle.dump(mediapipe_points_by_frame, f)
