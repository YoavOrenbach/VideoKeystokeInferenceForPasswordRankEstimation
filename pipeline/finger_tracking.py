"""
finger_tracking.py
------------------
Fingertip tracking via SAM3 semantic segmentation, optionally guided by MediaPipe.

For each video frame, SAM3 is run with text prompts (e.g. "thumb fingers") to
segment the requested finger types. If use_mediapipe_backbone is True (default),
the extracted touch points are matched to the nearest MediaPipe positions from
the previous stage, providing temporal consistency. A FingerSlotTracker assigns
detections to fixed identity slots using ID-loyalty matching (Phase 1) and
Hungarian-algorithm spatial matching (Phase 2), with optical flow fallback when
SAM3 loses a finger.

Results are saved to:
  <data_path>/finger_data/finger_tracks.pkl  — dict {slot_id: [(x,y), ...]}
  <data_path>/finger_data/finger_tracking.mp4 — visualization video
"""

import cv2
import numpy as np
import os
import pickle
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
from ultralytics.models.sam import SAM3VideoSemanticPredictor
from scipy.optimize import linear_sum_assignment

FINGER_DATA_DIR = "finger_data"
CONF_THL = 0.7
IOU_THL = 0.5
PROMPTS = ["fingers"]
MAX_OPTICAL_FLOW_FRAMES = 100


class FingerTracker:
    """
    Tracks a single finger with optical flow fallback.

    Stores the last SAM3-predicted point and grayscale frame. When SAM3
    detection is unavailable, predict_optical_flow() propagates the position
    using Lucas-Kanade for up to MAX_OPTICAL_FLOW_FRAMES consecutive frames.
    """
    def __init__(self):
        self.last_sam_points = None
        self.last_gray_frame = None
        self.frames_since_detection = 0

    def update_points(self, points, gray_frame):
        """Update with SAM3 prediction points detection."""
        self.last_sam_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        self.last_gray_frame = gray_frame
        self.frames_since_detection = 0

    def predict_optical_flow(self, curr_gray):
        """Predict hand position using optical flow."""
        if self.last_sam_points is None or self.last_gray_frame is None:
            return None

        if self.frames_since_detection >= MAX_OPTICAL_FLOW_FRAMES:
            return None

        # Lucas-Kanade optical flow
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        new_points, status, error = cv2.calcOpticalFlowPyrLK(self.last_gray_frame, curr_gray, self.last_sam_points, None, **lk_params)

        if new_points is not None and status is not None:
            good_points = new_points[status.flatten() == 1]
            if len(good_points) == len(self.last_sam_points):
                # Update for next optical flow prediction
                self.last_sam_points = good_points.reshape(-1, 1, 2)
                self.last_gray_frame = curr_gray
                self.frames_since_detection += 1
                #return good_points.reshape(-1, 2).tolist()
                return tuple(good_points.squeeze())

        return None


class FingerSlotTracker:
    """
    Maintains consistent finger identity across frames by assigning detections
    to fixed-index slots.

    Assignment proceeds in four phases each frame:
      1. ID Loyalty  — slots that previously saw ByteTrack ID X keep it.
      2. Spatial     — remaining unmatched slots/tracks are paired by Hungarian algorithm.
      3. New tracks  — leftover tracks fill empty (None) slots in order.
      4. Optical flow — slots with no match fall back to FingerTracker optical flow.

    After processing the full video, slot histories are available in self.tracks
    as {slot_idx: [(x, y), ...]}.
    """
    def __init__(self, num_fingers):
        self.num_fingers = num_fingers

        # History of positions: {0: [(x,y), (None,None)...], ...}
        self.tracks = {i: [] for i in range(num_fingers)}
        self.num_invalid = {i: 0 for i in range(num_fingers)}
        self.finger_tracker = [FingerTracker() for _ in range(num_fingers)]

        # Current active state
        self.current_positions = [None] * num_fingers

        # MAP: Which ByteTrack ID currently belongs to which Slot?
        # Format: {slot_index: byte_track_id}
        self.slot_to_id_map = {}

    def update(self, active_tracks, gray_frame):
        """
        active_tracks: list of tuples/objects containing (x, y, track_id)
        Example input: [(100, 200, 5), (150, 220, 8), ...]
        """
        # Prepare data structures
        # active_tracks_dict = {track_id: (x, y)}
        active_tracks_dict = {t[2]: (t[0], t[1]) for t in active_tracks}

        # Sets to keep track of what has been matched this frame
        unmatched_slots = set(range(self.num_fingers))
        unmatched_track_ids = set(active_tracks_dict.keys())

        # --- PHASE 1: ID Matching (The "Loyalty" Phase) ---
        # If a slot was previously assigned ID X, and ID X is here, keep it.
        for slot_idx, tracked_id in list(self.slot_to_id_map.items()):
            if tracked_id in active_tracks_dict:
                # Perfect match found
                pos = active_tracks_dict[tracked_id]
                self.current_positions[slot_idx] = pos

                # Remove from pools
                unmatched_slots.remove(slot_idx)
                unmatched_track_ids.remove(tracked_id)
            else:
                # The ID this slot was watching is gone (track died/lost).
                # We remove the map entry so this slot is free to find a new ID via distance.
                del self.slot_to_id_map[slot_idx]

        # --- PHASE 2: Spatial Matching (The "Recovery" Phase) ---
        # Only run this on Slots that have NO ID match and Tracks that have NO Slot match
        if len(unmatched_slots) > 0 and len(unmatched_track_ids) > 0:

            # Convert sets to lists for indexing
            free_slots = list(unmatched_slots)  # e.g., [0, 2]
            free_track_ids = list(unmatched_track_ids)  # e.g., [105, 108]

            # Get coordinates
            # Note: logic for "current_positions" needs care.
            # If current_position is None, we can't calculate distance.
            # We only try to match slots that have a 'last known position'.
            valid_free_slots = [s for s in free_slots if self.current_positions[s] is not None]

            if len(valid_free_slots) > 0:
                slot_coords = np.array([self.current_positions[s] for s in valid_free_slots])
                track_coords = np.array([active_tracks_dict[tid] for tid in free_track_ids])

                # Cost Matrix
                diff = slot_coords[:, np.newaxis, :] - track_coords[np.newaxis, :, :]
                dists = np.linalg.norm(diff, axis=2)

                # Hungarian Algo
                row_ind, col_ind = linear_sum_assignment(dists)

                for r, c in zip(row_ind, col_ind):
                    slot_idx = valid_free_slots[r]
                    track_id = free_track_ids[c]
                    new_pos = active_tracks_dict[track_id]

                    # Update State
                    self.current_positions[slot_idx] = new_pos

                    # IMPORTANT: Update the ID Map!
                    # We just discovered that ByteTrack ID '108' is actually 'Finger 2'.
                    # Remember this for the next frame (Phase 1).
                    self.slot_to_id_map[slot_idx] = track_id

                    # Remove from unmatched pools (used for Phase 3)
                    unmatched_slots.remove(slot_idx)
                    unmatched_track_ids.remove(track_id)

        # --- PHASE 3: New/Leftover handling ---
        # If there are still tracks left and empty slots (None), fill them
        # (This handles the start of the video or new fingers entering)
        sorted_free_tracks = sorted(list(unmatched_track_ids))  # Sort by ID or X-coord

        for track_id in sorted_free_tracks:
            # Find first slot that is None (truly empty/uninitialized)
            # We do this to fill the array for the first time
            for slot_idx in unmatched_slots:
                if self.current_positions[slot_idx] is None:
                    # Found an empty slot, assign it
                    self.current_positions[slot_idx] = active_tracks_dict[track_id]
                    self.slot_to_id_map[slot_idx] = track_id
                    unmatched_slots.remove(slot_idx)
                    break  # Move to next track

        # --- PHASE 4: Update Finger Trackers ---
        for slot_idx, tracked_id in list(self.slot_to_id_map.items()):
            # In case mask result is None predict with optical flow, otherwise, only update with current points
            if self.current_positions[slot_idx] != (None, None):
                self.finger_tracker[slot_idx].update_points(self.current_positions[slot_idx], gray_frame)
            else:
                self.current_positions[slot_idx] = self.finger_tracker[slot_idx].predict_optical_flow(gray_frame)

        # --- PHASE 5: Update History ---
        for i in range(self.num_fingers):
            # Check if this slot was updated this frame
            # We can infer this: did we find a match or hold an ID?
            # Actually, simplest way:
            # If the slot is in unmatched_slots at this point, it means we found NOTHING for it.
            if i in unmatched_slots:
                self.tracks[i].append((None, None))
                self.num_invalid[i] += 1
                # Note: We keep self.current_positions[i] as the old value
                # so we can try to match it next frame.
            else:
                self.tracks[i].append(self.current_positions[i])

        return [p for p in self.current_positions if p is not None]


def calculate_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Calculate Intersection over Union between two masks"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    overlap = np.any(np.logical_and(mask1, mask2))

    if union == 0:
        return 0.0
    return intersection / union


def boxes_overlap(box1, box2):
    """Return True if two axis-aligned bounding boxes overlap."""
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2

    return not (
        x2a <= x1b or  # A is left of B
        x2b <= x1a or  # B is left of A
        y2a <= y1b or  # A is above B
        y2b <= y1a     # B is above A
    )


def calculate_bbox_iou(box1, box2) -> float:
    """Calculate Intersection over Union between two bounding boxes (xyxy format)."""
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2

    inter_x1 = max(x1a, x1b)
    inter_y1 = max(y1a, y1b)
    inter_x2 = min(x2a, x2b)
    inter_y2 = min(y2a, y2b)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = (x2a - x1a) * (y2a - y1a)
    area_b = (x2b - x1b) * (y2b - y1b)
    union = area_a + area_b - intersection

    if union == 0:
        return 0.0
    return intersection / union


def is_same_finger_bbox(box1, box2, iou_threshold: float = IOU_THL) -> bool:
    """
    Return True if two bounding boxes likely belong to the same finger.

    Two conditions are checked (either is sufficient):
    1. Bbox IoU > iou_threshold  — significant mutual overlap.
    2. One box's four corners are all within the other (exact containment).
       Standard IoU misses this case because the union is dominated by the
       larger box, keeping the ratio low even when the smaller detection is
       entirely redundant.

    The caller should keep whichever detection has higher confidence (already
    handled by the greedy confidence-sorted loop in deduplicate_masks).
    """
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2

    inter_x1 = max(x1a, x1b)
    inter_y1 = max(y1a, y1b)
    inter_x2 = min(x2a, x2b)
    inter_y2 = min(y2a, y2b)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    if intersection == 0.0:
        return False

    area_a = (x2a - x1a) * (y2a - y1a)
    area_b = (x2b - x1b) * (y2b - y1b)
    union = area_a + area_b - intersection

    if union > 0 and intersection / union > iou_threshold:
        return True

    # Containment check: if 80%+ of the smaller box lies inside the larger box
    # they are the same finger even when exact containment doesn't hold.
    min_area = min(area_a, area_b)
    if min_area > 0 and intersection / min_area > 0.8:
        return True

    return False


def deduplicate_masks(masks: np.ndarray, bboxes: np.ndarray, confidences: np.ndarray,
                      iou_threshold: float = IOU_THL) -> Tuple[List[int], np.ndarray]:
    """
    Deduplicate same-finger detections and merge their pixel masks.

    SAM3 partitions pixels without overlap between masks, so pixel-level IoU
    is always 0 for distinct masks.  Bounding-box IoU / containment is used to
    identify duplicates instead.  When two detections are deemed the same finger,
    their pixel masks are OR-merged so the combined mask covers the full finger.
    The representative index (highest confidence) is kept for bbox / track-id
    purposes.

    Args:
        masks: Array of shape (N, H, W)
        bboxes: Array of shape (N, 4) in xyxy format
        confidences: Array of shape (N,)
        iou_threshold: Bbox IoU above which two detections are the same finger

    Returns:
        kept_indices: index of the highest-confidence detection per finger group
        merged_masks: array of shape (G, H, W) with one OR-merged mask per group
    """
    if len(bboxes) == 0:
        return [], np.empty((0,) + masks.shape[1:], dtype=masks.dtype)

    sorted_indices = np.argsort(confidences)[::-1]
    kept: List[int] = []
    merged: List[np.ndarray] = []

    for idx in sorted_indices:
        matched_group = None
        for g, kept_idx in enumerate(kept):
            if is_same_finger_bbox(bboxes[idx], bboxes[kept_idx], iou_threshold):
                matched_group = g
                break

        if matched_group is None:
            kept.append(idx)
            merged.append(masks[idx].copy())
        else:
            # OR-merge into the existing group's mask
            merged[matched_group] = np.logical_or(merged[matched_group], masks[idx])

    return kept, np.array(merged)


def select_top_non_overlapping_masks(masks: np.ndarray,bboxes: np.ndarray, confidences: np.ndarray, num_expected: int) -> Tuple[List[int], List[float]]:
    """
    Select top N non-overlapping masks based on confidence

    Args:
        masks: Array of shape (N, H, W)
        confidences: Array of shape (N,)
        track_ids: Array of shape (N,)
        num_expected: Number of masks to select (e.g., 2 for both thumbs)

    Returns:
        (selected_indices, selected_confidences)
    """
    if len(masks) == 0:
        return [], []

    # Sort by confidence (descending)
    sorted_indices = np.argsort(confidences)[::-1]

    selected = []
    selected_confidences = []

    for idx in sorted_indices:
        if len(selected) >= num_expected:
            break

        current_mask = masks[idx]
        current_box = bboxes[idx]

        # Check if this mask overlaps significantly with any already selected
        is_overlapping = False
        for selected_idx in selected:
            selected_mask = masks[selected_idx]
            selected_box = bboxes[selected_idx]
            iou = calculate_mask_iou(current_mask, selected_mask)

            if (iou > IOU_THL) or boxes_overlap(current_box, selected_box):
                is_overlapping = True
                break

        if not is_overlapping:
            selected.append(idx)
            selected_confidences.append(confidences[idx])

    return selected, selected_confidences


def extract_touch_point(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Extract touch point (max Y value) from mask

    Args:
        mask: Binary mask

    Returns:
        (x, y) touch point coordinates
    """
    if mask is None or not mask.any():
        return (None, None)

    # Find all points in mask
    y_coords, x_coords = np.where(mask)

    if len(y_coords) == 0:
        return (None, None)

    # Get maximum Y (lowest point in image)
    max_y = np.max(y_coords)

    # Average X coordinates near max Y for stability
    near_max_y = y_coords >= (max_y - 2)
    touch_x = int(np.mean(x_coords[near_max_y]))
    touch_y = int(max_y)

    return (touch_x, touch_y)


def calculate_distance(point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def find_closest_points(frame_points, mediapipe_points):
    """
    Match SAM3 touch points to MediaPipe reference points by nearest-neighbour.

    For each MediaPipe reference point, finds the closest unmatched SAM3 track
    point. Used to anchor SAM3 detections to the MediaPipe backbone positions.

    Args:
        frame_points: Dict {track_id: (x, y)} of SAM3-detected touch points.
        mediapipe_points: List of (x, y) reference positions from MediaPipe.

    Returns:
        List of (x, y, track_id) tuples — one per MediaPipe reference point,
        in the same order, with the closest SAM3 point assigned to each.
    """
    closest_tracks = set()
    current_frame_points = []
    for point in mediapipe_points:
        if point is None:
            continue
        min_dist = np.inf
        closest_point = None
        for track_id in frame_points:
            if track_id not in closest_tracks:
                (x, y) = frame_points[track_id]
                distance = calculate_distance(point, (x, y))
                if distance < min_dist:
                    closest_point = (x, y, track_id)
                    min_dist = distance
        if closest_point is not None:
            current_frame_points.append(closest_point)
            closest_tracks.add(closest_point[2])

    return current_frame_points


def track_fingers(video_path: str, data_path: str, fingers: List[str] = ['thumb', 'index'], num_fingers: int = 2,
                  view="front", distance="close", sam3_model_path="sam3.pt", save_video=True) -> dict[int, List]:
    """
    Track fingertips in video using SAM3 semantic segmentation

    Args:
        video_path: Path to video file
        fingers: List of finger types to track ('thumb', 'index', etc.)
        num_hands: Number of hands in video (1 or 2)

    Returns:
        Dict mapping frame_id to list of TouchPoint objects
    """
    output_dir = os.path.join(data_path, FINGER_DATA_DIR)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Tracking {num_fingers} fingers")
    print(f"Fingers to track: {fingers}")

    # Build semantic prompts
    prompts = PROMPTS

    print(f"Using semantic prompts: {prompts}")

    conf_thl = CONF_THL
    if view != "front":
        conf_thl = 0.6
    if distance != "close":
        conf_thl = 0.6

    # Initialize SAM3 semantic predictor
    overrides = dict(
        conf=conf_thl,
        task="segment",
        mode="predict",
        model=sam3_model_path,
        device="cuda",
        half=True,
        exist_ok=True,
        save=False,  # Don't save prediction images/videos
        save_txt=False,  # Don't save label files
        save_conf=False,  # Don't save confidence scores
        save_crop=False,  # Don't save cropped predictions
        show=False,  # Don't show results
        show_labels=False,  # Don't show labels
        show_conf=False,  # Don't show confidence
        stream_buffer=False,  # Disable buffer for lower memory
        visualize=False  # Don't create intermediate visualizations
    )

    predictor = SAM3VideoSemanticPredictor(overrides=overrides)
    slot_manager = FingerSlotTracker(num_fingers)
    with open(f"{output_dir}/mediapipe_points_by_frame.pkl", 'rb') as file:
        mediapipe_points_by_frame = pickle.load(file)

    # Run prediction with semantic prompts
    print("\nRunning SAM3 semantic segmentation...")
    results_generator = predictor(source=video_path, text=prompts, stream=True)

    # Process each frame
    frame_count = 0
    for frame_idx, result in enumerate(results_generator):
        if frame_idx % 100 == 0:
            print(f"  Processing frame {frame_idx}...")

        current_frame_points = []
        frame = result.orig_img
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if hasattr(result, 'masks') and result.masks is not None:
            # Extract masks, confidences, and track IDs
            masks = result.masks.data.cpu().numpy()  # Shape: (N, H, W)

            # Get confidences
            if hasattr(result.boxes, 'conf'):
                confidences = result.boxes.conf.cpu().numpy()
            else:
                # If no confidence, use ones
                confidences = np.ones(len(masks))

            # Get track IDs
            if hasattr(result.boxes, 'id') and result.boxes.id is not None:
                track_ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                # If no tracking IDs, use indices
                track_ids = np.arange(len(masks))

            # Deduplicate same-finger detections and merge their masks so
            # the touch point is extracted from the full finger coverage.
            bboxes = result.boxes.xyxy.cpu().numpy()
            unique_indices, merged_masks = deduplicate_masks(masks, bboxes, confidences)

            frame_points = {}
            for i, idx in enumerate(unique_indices):
                mask = merged_masks[i].astype(bool)
                touch_point = extract_touch_point(mask)
                track_id = int(track_ids[idx])
                if touch_point != (None, None):
                    frame_points[track_id] = (touch_point[0], touch_point[1])

            current_frame_points = find_closest_points(frame_points, mediapipe_points_by_frame[frame_idx])
            slot_manager.update(current_frame_points, gray_frame)

        frame_count = frame_idx + 1

    print(f"\n✓ Processed {frame_count} frames")
    print(f"✓ Detected touch points in {len(slot_manager.tracks)} frames")

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    out = None
    if save_video:
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(f"{output_dir}/finger_tracking.mp4", fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ordered_points = []
        for tid in slot_manager.tracks:
            ordered_points.append((slot_manager.tracks[tid][frame_idx]))

        if ordered_points is not None:
            for idx, pt in enumerate(ordered_points):
                if pt != (None, None):
                    cx, cy = int(pt[0]), int(pt[1])
                    # Draw specific colors for specific fingers to verify consistency
                    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
                    color = colors[idx % len(colors)]

                    cv2.circle(frame, (cx, cy), 5, color, -1)
                    cv2.putText(frame, f"{idx}", (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        frame_idx += 1
        cv2.imshow("finger tracking", frame)
        if cv2.waitKey(1) == 27: break

        if out:
            out.write(frame)

    cap.release()
    cv2.destroyAllWindows()

    with open(f'{output_dir}/finger_tracks.pkl', 'wb') as f:
        pickle.dump(slot_manager.tracks, f)

    return slot_manager.tracks
