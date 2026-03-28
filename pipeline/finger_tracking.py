"""
Direct SAM3 semantic segmentation for fingertip tracking
Uses semantic prompts ("thumb fingers", "index fingers") for robust tracking
No MediaPipe needed - cleaner and more accurate!
"""

import cv2
import numpy as np
import os
import pickle
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
from ultralytics.models.sam import SAM3VideoSemanticPredictor
from scipy.optimize import linear_sum_assignment
from pipeline.keyboard_tracker import load_corners_numpy

FINGER_DATA_DIR = "finger_data"
CONF_THL = 0.7
IOU_THL = 0.5
PROMPTS = {
            'thumb': 'thumb fingers',
            'index': 'index fingers',
            'middle': 'middle fingers',
            'ring': 'ring fingers',
            'pinky': 'pinky fingers'
        }
MAX_OPTICAL_FLOW_FRAMES = 100


class FingerTracker:
    """Tracks individual finger points with optical flow fallback."""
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
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2

    return not (
        x2a <= x1b or  # A is left of B
        x2b <= x1a or  # B is left of A
        y2a <= y1b or  # A is above B
        y2b <= y1a     # B is above A
    )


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


def merge_masks(masks, bboxes, selected_indices):
    masks_len = len(masks)
    if masks_len == 0:
        return masks

    masks_map = {idx: masks[idx] for idx in selected_indices}

    for i in range(masks_len):
        if i not in selected_indices:
            for idx in selected_indices:
                mask_overlap = calculate_mask_iou(masks[i], masks[idx]) > IOU_THL
                bbox_overlap = boxes_overlap(bboxes[i], bboxes[idx])

                if mask_overlap or bbox_overlap:
                    masks_map[idx] = masks[idx] | masks[i]

    merged_masks = list(masks_map.values())
    return merged_masks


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


def extract_closest_point_to_screen(mask: np.ndarray,
                                    screen_corners: np.ndarray,
                                    k_candidates: int = 15) -> Optional[Tuple[int, int]]:
    """
    Extracts the point on the finger mask that is closest to (or deepest inside)
    the smartphone screen polygon.

    Args:
        mask: Binary mask of the finger (uint8 or boolean).
        screen_corners: Numpy array of shape (4, 2) containing the (x, y)
                        coordinates of the screen corners.

    Returns:
        (x, y) coordinates of the fingertip, or (None, None) if extraction fails.
    """
    if mask is None or not mask.any():
        return None, None

    # 1. Extract the contour of the finger mask
    # We only check the boundary points to save computation time
    mask_uint8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None, None

    c = max(contours, key=cv2.contourArea)
    pts = c.squeeze()  # Shape: (N, 2)

    if pts.ndim == 1:
        pts = np.expand_dims(pts, axis=0)

    # 2. Vectorized Pre-filter: Distance to Screen Centroid
    # Calculate the center point of the screen (mean of the 4 corners)
    screen_center = np.mean(screen_corners, axis=0)  # Shape: (2,)

    # Vectorized squared distance from ALL contour points to the screen center instantly.
    # We use squared distance to save the CPU from computing square roots.
    dists_to_center = np.sum((pts - screen_center) ** 2, axis=1)

    # 3. Isolate the subset of candidate points
    # np.argpartition is O(N) and much faster than np.argsort which is O(N log N)
    k = min(k_candidates, len(pts))
    candidate_indices = np.argpartition(dists_to_center, k - 1)[:k]
    candidate_points = pts[candidate_indices]

    # 4. Exact Polygon Test only on the small subset
    screen_polygon = np.array(screen_corners, dtype=np.float32)
    distances = np.zeros(k, dtype=np.float32)

    for i, pt in enumerate(candidate_points):
        pt_tuple = (float(pt[0]), float(pt[1]))
        distances[i] = cv2.pointPolygonTest(screen_polygon, pt_tuple, measureDist=True)

    # 4. Find the max distance and average the nearby points
    max_dist = np.max(distances)

    # Create a boolean mask for points within 'dist_threshold' of the maximum
    near_max_mask = distances >= (max_dist - 2)
    best_points = candidate_points[near_max_mask]

    # Average the X and Y coordinates of the best points
    touch_x = int(np.mean(best_points[:, 0]))
    touch_y = int(np.mean(best_points[:, 1]))

    return touch_x, touch_y


def extract_touch_point_parabola(mask: np.ndarray,search_radius: int = 15) -> Optional[Tuple[float, float]]:
    """
    Extracts sub-pixel touch point by fitting a parabola to the fingertip contour.

    Args:
        mask: Binary mask (uint8) where finger is non-zero.
        search_radius: How many pixels along the contour to use for fitting.
                       10-20 is usually good for fingertips.

    Returns:
        (x, y) tuple with sub-pixel float precision, or (None, None) if failed.
    """
    if mask is None or not np.any(mask):
        return None, None

    # 1. Get the contour of the mask
    # RETR_EXTERNAL ensures we just get the outer boundary
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None, None

    # Assume the largest contour is the finger (handles minor noise blobs)
    c = max(contours, key=cv2.contourArea)
    points = c.squeeze()  # Shape (N, 2)

    if len(points.shape) < 2 or len(points) < 5:
        return None, None

    # 2. Find the rough tip (pixel with max Y)
    # Note: In image coords, higher Y is lower on the screen (the tip)
    max_y_idx = np.argmax(points[:, 1])
    rough_tip = points[max_y_idx]

    # 3. Gather neighborhood points for the fit
    # We grab points closer to the tip spatially, or just by index if contour is dense.
    # Using index slicing is faster and usually sufficient for continuous contours.

    num_points = len(points)
    # Indices: [idx - radius, ..., idx, ..., idx + radius] (handling wrap-around)
    indices = np.arange(max_y_idx - search_radius, max_y_idx + search_radius + 1)
    indices = indices % num_points  # Wrap around indices

    tip_contour = points[indices]

    # 4. Fit a Parabola: y = ax^2 + bx + c
    # We want to predict y based on x.
    x_data = tip_contour[:, 0]
    y_data = tip_contour[:, 1]

    # Safety check: avoid fitting if x_data has too little variance (vertical line)
    if np.var(x_data) < 0.5:
        # Fallback to simple average if the tip is perfectly flat/vertical
        return float(rough_tip[0]), float(rough_tip[1])

    try:
        # Fit 2nd degree polynomial
        poly_coeffs = np.polyfit(x_data, y_data, 2)
        a, b, c = poly_coeffs

        # 5. Calculate the Vertex
        # The vertex x-coordinate of a parabola ax^2+bx+c is -b / (2a)
        # However, we only trust the vertex if 'a' implies a "fingertip" shape (concave down visually)
        # In image coords (Y down), a fingertip pointing down is a local Maximum in Y.
        # This implies 'a' should be negative?
        # Wait: Higher Y is "down". To have a MAX Y, the parabola must open "down" in math terms
        # (inverted U). So 'a' must be negative.

        if abs(a) < 1e-6:  # Linear/Flat line, no vertex
            return float(rough_tip[0]), float(rough_tip[1])

        vertex_x = -b / (2 * a)
        vertex_y = a * (vertex_x ** 2) + b * vertex_x + c

        # 6. Sanity Check
        # If the fitted vertex is wildly far from our rough tip (e.g., > 10 pixels),
        # the fit probably exploded due to noise. Revert to rough tip.
        dist = np.sqrt((vertex_x - rough_tip[0]) ** 2 + (vertex_y - rough_tip[1]) ** 2)
        if dist > 10.0:
            return float(rough_tip[0]), float(rough_tip[1])

        return vertex_x, vertex_y

    except np.linalg.LinAlgError:
        return float(rough_tip[0]), float(rough_tip[1])

def calculate_distance(point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def find_closest_points(frame_points, mediapipe_points):
    closest_tracks = set()
    current_frame_points = []
    for point in mediapipe_points:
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


def find_closest_points_to_screen(frame_points, screen_frame_corners, num_points):
    closest_tracks = set()
    current_frame_points = []
    top_left, top_right, bottom_right, bottom_left = screen_frame_corners
    bottom_y = min(bottom_right[1], bottom_left[1])
    #screen_polygon = np.array(screen_frame_corners, dtype=np.float32)
    for _ in range(num_points):
        min_dist = np.inf
        closest_point = None
        for track_id in frame_points:
            if track_id not in closest_tracks:
                (x, y) = frame_points[track_id]
                #pt_tuple = (float(x), float(y))
                #distance = cv2.pointPolygonTest(screen_polygon, pt_tuple, measureDist=True)
                distance = 0
                if y < bottom_y:
                    distance = bottom_y - y
                if distance < min_dist:
                    closest_point = (x, y, track_id)
                    min_dist = distance
                if closest_point is not None:
                    current_frame_points.append(closest_point)
                    closest_tracks.add(closest_point[2])
    return current_frame_points

def track_fingers(video_path: str, data_path: str, fingers: List[str] = ['thumb', 'index'], num_fingers: int = 2,
                  view="front", distance="close", sam3_model_path="sam3.pt", use_mediapipe_backbone=True ,save_video=True) -> dict[int, List]:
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

    # Calculate expected number of detections per frame
    num_expected = num_fingers
    loaded_corners, _ = load_corners_numpy(data_path)

    print(f"Tracking {num_fingers} fingers")
    print(f"Fingers to track: {fingers}")

    # Build semantic prompts
    prompts = [PROMPTS[finger] for finger in fingers if finger in PROMPTS]

    if not prompts:
        raise ValueError(f"No valid finger types. Choose from: {list(PROMPTS.keys())}")
    elif len(prompts) == 1:
        prompts = prompts[0]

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
        #verbose=False,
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

            if use_mediapipe_backbone:
                frame_points = {}
                for idx in range(len(masks)):
                    mask = masks[idx].astype(bool)
                    #touch_point = extract_touch_point(mask)
                    touch_point = extract_closest_point_to_screen(mask, loaded_corners[frame_idx])
                    track_id = int(track_ids[idx])
                    if touch_point != (None, None):
                        frame_points[track_id] = (touch_point[0], touch_point[1])

                current_frame_points = find_closest_points(frame_points, mediapipe_points_by_frame[frame_idx])
                slot_manager.update(current_frame_points, gray_frame)
            else:
                # Select top non-overlapping masks
                bboxes = result.boxes.xyxy.cpu().numpy()
                selected_indices, selected_confs = select_top_non_overlapping_masks(masks, bboxes, confidences,num_expected)

                # merged_masks = merge_masks(masks, bboxes, selected_indices)
                # for idx, mask in zip(selected_indices, merged_masks):
                #     mask = mask.astype(bool)

                # Extract touch points from selected masks
                for idx, conf in zip(selected_indices, selected_confs):
                    mask = masks[idx].astype(bool)
                    #touch_point = extract_touch_point(mask)
                    touch_point = extract_closest_point_to_screen(mask, loaded_corners[frame_idx])
                    track_id = int(track_ids[idx])
                    current_frame_points.append((touch_point[0], touch_point[1], track_id))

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
