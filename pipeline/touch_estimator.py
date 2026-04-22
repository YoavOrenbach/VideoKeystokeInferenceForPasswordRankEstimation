import cv2
import numpy as np
import os
import pickle
import scipy.signal
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from skimage.filters import threshold_otsu
import pandas as pd
from pipeline.keyboard_tracker import load_corners_numpy

FINGER_DATA_DIR = "finger_data"
SCREEN_FINGER_EPS = 10
PROM_THL = 10


def interpolate_tracks(track_dict, max_gap=5):
    """
    Fills None values in the track dictionary using linear interpolation.

    Args:
        track_dict: {track_id: [(x,y), None, (x,y)...]}
        max_gap: Maximum number of consecutive NaNs to fill.
                 If a finger is lost for 100 frames, maybe we shouldn't connect the lines.
    """
    cleaned_tracks = {}

    for track_id, points in track_dict.items():
        # 1. Convert list of tuples to DataFrame (Separating X and Y)
        # Points look like [(100, 200), None, (102, 205)...]
        df = pd.DataFrame(points, columns=['x', 'y'])

        # 2. Interpolate
        # 'linear' connects points with a straight line.
        # limit_direction='both' handles missing starts/ends if needed (though usually risky).
        # limit=max_gap ensures we don't draw lines across massive occlusions.
        df['x'] = df['x'].interpolate(method='linear', limit=max_gap, limit_direction='forward')
        df['y'] = df['y'].interpolate(method='linear', limit=max_gap, limit_direction='forward')

        # 3. Handle edges (Optional)
        # If the video starts with None, interpolate won't fix the start.
        # You can use bfill() (backfill) or leave them as None.
        df = df.bfill().ffill()

        # 4. Convert back to list of tuples
        # We check for NaN because interpolate might leave some if max_gap was exceeded
        cleaned_points = []
        for _, row in df.iterrows():
            if pd.isna(row['x']) or pd.isna(row['y']):
                cleaned_points.append(None)
            else:
                cleaned_points.append((row['x'], row['y']))

        cleaned_tracks[track_id] = cleaned_points

    return cleaned_tracks


def find_typing_candidates_spatial(all_finger_data, min_variance_threshold=0.5):
    """
    Identifies "active" fingers by clustering them into "upper" (typing)
    and "lower" (holding) groups based on their mean Y-position.

    Args:
        all_finger_data (np.array): Shape (num_fingers, num_frames, 2)
        min_variance_threshold (float): A small threshold to also ensure
                                        the finger isn't 100% static.

    Returns:
        tuple: (
            candidate_indices (np.array): Original indices of the "active" fingers.
            candidate_data (np.array): The data for ONLY those fingers.
        )
    """
    print("--- Running Spatial Pre-Filter: Finding Typing Fingers ---")

    num_fingers, num_frames, _ = all_finger_data.shape

    if num_fingers <= 2:
        # Not enough fingers to cluster, assume all are candidates
        print("Warning: 2 or fewer fingers detected. Skipping clustering.")
        return all_finger_data

    # 1. Calculate Mean Y and Y-Variance for all fingers
    finger_stats = []
    for f_idx in range(num_fingers):
        y_signal = all_finger_data[f_idx, :, 1]
        y_mean = np.mean(y_signal)
        y_variance = np.var(y_signal)
        finger_stats.append({
            "original_index": f_idx,
            "y_mean": y_mean,
            "y_variance": y_variance
        })

    # 2. Use KMeans (k=2) to find the "upper" and "lower" clusters
    y_means_data = np.array([stat["y_mean"] for stat in finger_stats]).reshape(-1, 1)

    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(y_means_data)
    cluster_centers = kmeans.cluster_centers_.flatten()

    # 3. Identify the "typing" cluster (the one with the LOWER mean Y)
    typing_cluster_label = np.argmin(cluster_centers)

    print(f"Identified two groups. Typing cluster center (Y-mean): {cluster_centers[typing_cluster_label]:.2f}")

    # 4. Filter for fingers in the typing cluster
    candidate_indices = []
    for i, stat in enumerate(finger_stats):
        cluster_label = kmeans.labels_[i]

        # Check if this finger belongs to the "typing" cluster
        if cluster_label == typing_cluster_label:

            # Additional check: ensure the finger has *some* movement
            if stat["y_variance"] > min_variance_threshold:
                candidate_indices.append(stat["original_index"])
            else:
                print(f"  > Finger {stat['original_index']} in typing cluster, but REJECTED (too static).")

    candidate_indices = np.array(candidate_indices)
    candidate_data = all_finger_data[candidate_indices, :, :]

    print(f"Identified {len(candidate_indices)} typing candidate fingers.")
    print(f"Original finger indices: {candidate_indices}")

    return candidate_data


def find_keypress_peaks(all_finger_data, data_path, view="front"):
    """
    Implements the paper's method:
    1. Calculate Y-acceleration for 8 fingers.
    2. Find all negative peaks and their prominences.
    3. Fit a 2-component GMM to the prominences.
    4. Find the threshold in the "dip" between GMM hills.
    5. Filter peaks by this threshold.

    Args:
        all_finger_data (np.array): Shape (num_fingers, num_frames, 2)

    Returns:
        list: A list of tuples (finger_index, frame_index) of detected keypresses.
    """

    num_fingers, num_frames, _ = all_finger_data.shape
    all_peak_prominences = []  # Stores prominences of ALL peaks
    all_peak_indices = []  # Stores (finger_idx, frame_idx) for ALL peaks
    all_accel_indices = []

    print("\n--- Calculating Acceleration and Finding All Peaks ---")

    for f_idx in range(num_fingers):
        # 1. Get y-signal and calculate acceleration
        y_signal = all_finger_data[f_idx, :, 1]

        # VERY IMPORTANT: Smooth the signal before taking derivatives
        # This reduces sensor noise. A window of 7-11 is typical.
        y_smooth = scipy.signal.savgol_filter(y_signal, window_length=9, polyorder=4)

        # Calculate velocity (1st derivative)
        vel_y = np.gradient(y_smooth)

        # Calculate acceleration (2nd derivative)
        accel_y = np.gradient(vel_y)

        # 2. Find negative peaks (local minima)
        # We find peaks in the *inverted* signal
        # We set a minimal prominence (e.g., 0.1) to avoid pure noise
        peaks, properties = scipy.signal.find_peaks(
            y_smooth,
            distance=5,
            prominence=0.1
        )

        prominences = properties['prominences']

        # Store all found peaks for later filtering
        all_peak_prominences.extend(prominences)
        for i, p_idx in enumerate(peaks):
            all_peak_indices.append({
                "finger": f_idx,
                "frame": p_idx,
                "prominence": prominences[i]
            })

        accel_peaks, _ = scipy.signal.find_peaks(-accel_y, distance=5, prominence=0)
        for i, p_idx in enumerate(accel_peaks):
            all_accel_indices.append({"finger": f_idx, "frame": p_idx})

    print(f"Found {len(all_peak_prominences)} total potential peaks across all fingers.")

    # Reshape data for sklearn
    prom_data = np.array(all_peak_prominences)

    if len(prom_data) < 10:
        print("Not enough peaks found to model. Exiting.")
        return []

    mu = np.mean(prom_data)
    sigma = np.std(prom_data)
    threshold1 = mu + sigma

    threshold2 = threshold_otsu(prom_data)

    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
    kmeans.fit(prom_data.reshape(-1, 1))
    threshold3 = np.mean(kmeans.cluster_centers_)

    # Fit a 2-component GMM (noise vs. keypress)
    gmm = GaussianMixture(n_components=2, random_state=0).fit(prom_data.reshape(-1, 1))
    threshold4 = np.mean(gmm.means_)

    prominence_threshold = threshold4
    if view != "front" or prominence_threshold > 40:
        prominence_threshold = PROM_THL
    print(f"statistical threshold: {threshold1:.2f}, otsu threhsold: {threshold2:.2f}, kmeans threshold: {threshold3:.2f}, gmm threshold: {threshold4:}")
    print(f"Final prominence threshold: {prominence_threshold}")

    # --- Filter Peaks by the Threshold ---
    print("\n--- Filtering Peaks ---")

    keystroke_finger_data = []
    loaded_corners, loaded_metadata = load_corners_numpy(data_path)
    for peak in all_peak_indices:
        # 1. GMM (Temporal) Check
        if peak['prominence'] > prominence_threshold:
            # 2. Spatial Check
            frame_idx = peak['frame']
            finger_idx = peak['finger']

            # Get the (x,y) location of this specific peak
            fingertip_x = all_finger_data[finger_idx][frame_idx][0]
            fingertip_y = all_finger_data[finger_idx][frame_idx][1]

            screen_pts = loaded_corners[frame_idx]
            TL, TR, BR, BL = screen_pts[0], screen_pts[1], screen_pts[2], screen_pts[3]
            screen_x_min = min(TR[0], BR[0])
            screen_x_max = max(TL[0], BL[0])
            screen_y_min = min(BL[1], BR[1])
            screen_y_max = max(TL[1], BL[1])
            finger_near_screen = ((screen_x_min - SCREEN_FINGER_EPS) < fingertip_x < (screen_x_max + SCREEN_FINGER_EPS)) and \
                                 ((screen_y_min - SCREEN_FINGER_EPS) < fingertip_y < (screen_y_max + SCREEN_FINGER_EPS))
            finger_decelerating = False
            for accel_peak in all_accel_indices:
                if accel_peak['finger'] == finger_idx:
                    accel_frame = accel_peak['frame']
                    for i in range(-3, 4):
                        if (accel_frame+i) == frame_idx:
                            finger_decelerating = True
                            break
                if finger_decelerating:
                    break
            if finger_decelerating and finger_near_screen:
                keystroke_finger_data.append((finger_idx, frame_idx))

    print(f"Done. Filtered {len(all_peak_prominences)} peaks down to {len(keystroke_finger_data)} keystrokes.")

    return keystroke_finger_data, all_peak_indices


def estimate_touch_points(video_path, data_path, num_fingers, view="front", use_sam_pts=True):
    """
    Detect keystroke events from finger tracking data and save results.

    Loads finger track positions (SAM3 or MediaPipe), interpolates gaps,
    filters out non-typing fingers via spatial clustering, then detects
    keystroke peaks using GMM-thresholded prominence and spatial proximity
    to the screen.

    Saves three files under <data_path>/finger_data/:
      typing_finger_data.npy       — (num_typing_fingers, num_frames, 2) positions
      keystroke_finger_data.pkl    — list of (finger_idx, frame_idx) keystroke events
      all_peak_indices.pkl         — all candidate peaks with prominence scores

    Args:
        video_path: Path to the input video (used only to resolve data filenames).
        data_path: Root directory for this video's output data.
        num_fingers: Total number of tracked fingers (used when use_sam_pts=False).
        view: Camera orientation — "front", "side", or "angle".
        use_sam_pts: If True, load SAM3 finger_tracks.pkl; otherwise use MediaPipe data.
    """
    output_dir = os.path.join(data_path, FINGER_DATA_DIR)
    os.makedirs(output_dir, exist_ok=True)
    if use_sam_pts:
        with open(f"{output_dir}/finger_tracks.pkl", 'rb') as file:
            finger_tracks = pickle.load(file)
    else:
        with open(f"{output_dir}/mediapipe_points_by_frame.pkl", 'rb') as file:
            mediapipe_points_by_frame = pickle.load(file)
            finger_tracks = {i: [] for i in range(num_fingers)}
            for frame_idx, points in mediapipe_points_by_frame.items():
                for finger_idx, point in enumerate(points):
                    finger_tracks[finger_idx].append(point)

    filtered_tracks = {tid: pts for tid, pts in finger_tracks.items() if
                       (pts.count(None) < int(len(pts) / 2) and pts.count((None, None)) < int(len(pts) / 2))}
    interpolated_tracks = interpolate_tracks(filtered_tracks)
    all_finger_data = np.array([pts for pts in interpolated_tracks.values()])
    keystroke_finger_data_raw, all_peak_indices_raw = find_keypress_peaks(all_finger_data, data_path, view)

    # Determine which original finger indices actually produced keystrokes and
    # remap them to a compact 0..N-1 range so the network sees clean indices.
    typing_original_indices = sorted(set(orig for orig, _ in keystroke_finger_data_raw))
    index_map = {orig: new for new, orig in enumerate(typing_original_indices)}
    typing_finger_data = all_finger_data[typing_original_indices]
    keystroke_finger_data = [(index_map[orig], frame) for orig, frame in keystroke_finger_data_raw]

    # Keep only peaks that belong to a typing finger, with remapped indices.
    all_peak_indices = [
        {**p, 'finger': index_map[p['finger']]}
        for p in all_peak_indices_raw
        if p['finger'] in index_map
    ]

    print(f"GMM finger keystrokes: {keystroke_finger_data}")

    with open(f'{output_dir}/all_peak_indices.pkl', 'wb') as f:
        pickle.dump(all_peak_indices, f)
    np.save(f"{output_dir}/typing_finger_data.npy", typing_finger_data)
    with open(f"{output_dir}/keystroke_finger_data.pkl", 'wb') as file:
        pickle.dump(keystroke_finger_data, file)


def load_touch_data(data_path):
    """
    Load previously saved touch estimation results.

    Args:
        data_path: Root directory for this video's output data.

    Returns:
        typing_finger_data: np.ndarray of shape (num_fingers, num_frames, 2).
        keystroke_finger_data: List of (finger_idx, frame_idx) tuples.
        all_peak_indices: List of dicts with 'finger', 'frame', 'prominence' keys.
    """
    output_dir = os.path.join(data_path, FINGER_DATA_DIR)
    typing_finger_data = np.load(f"{output_dir}/typing_finger_data.npy")
    with open(f"{output_dir}/keystroke_finger_data.pkl", 'rb') as file:
        keystroke_finger_data = pickle.load(file)
    with open(f"{output_dir}/all_peak_indices.pkl", 'rb') as file:
        all_peak_indices = pickle.load(file)

    return typing_finger_data, keystroke_finger_data, all_peak_indices