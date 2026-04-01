import copy
import os, json
import numpy as np
import cv2
from collections import defaultdict
from typing import List, Tuple, Dict, Optional
from pipeline.keyboard_layout import QwertyKeyboardLayout, QwertyShiftKeyboardLayout, NumbersSymbolsKeyboardLayout, SymbolsShiftKeyboardLayout, Layout
from pipeline.keyboard_tracker import load_corners_numpy
from scipy.special import erf
from math import sqrt, pi

VIDEO_PROBS_DIR = "video_probs"
START_RATIO = 0.3
END_RATIO = 0.03
HORIZONTAL_RATIO = 0.07
SIGMA_X = 0.5*0.095  # smallest key width in normalized coordinates
SIGMA_Y = 0.5*0.09   # key height (uniform across all keys)


class VideoKeystrokeProbs:
    """
    Maps fingertip touch positions to per-key probability distributions.

    For each detected keystroke, the screen corners are used to compute a
    homography that projects the touch point into normalized keyboard space.
    A Gaussian integral over each key's bounding box (parameterized by SIGMA_X
    and SIGMA_Y) then gives the probability that the touch corresponded to that
    key. Probabilities are marginalized over all applicable keyboard layouts
    (QWERTY, QWERTY+Shift, Numbers/Symbols, Symbols+Shift) and normalized.

    Keyboard area estimation (start_kbd_ratio / end_kbd_ratio) can be set
    dynamically via set_keybaord_ratios() based on the observed touch positions,
    or left at the default values from START_RATIO / END_RATIO.
    """
    def __init__(self, use_gboard=True, use_apple=False, use_samsung=False, start_ratio=None, end_ratio=None):

        self.qwerty_layout = QwertyKeyboardLayout(use_gboard, use_apple, use_samsung)
        self.qwerty_shift_layout = QwertyShiftKeyboardLayout(use_gboard, use_apple, use_samsung)
        self.numbers_symbols_layout = NumbersSymbolsKeyboardLayout(use_gboard, use_apple, use_samsung)
        self.symbols_shift_layout = SymbolsShiftKeyboardLayout(use_gboard, use_apple, use_samsung)
        self.keyboard_layouts = [self.qwerty_layout, self.qwerty_shift_layout, self.numbers_symbols_layout, self.symbols_shift_layout]

        self.screen_aspect_ratio = None
        self.keystrokes_pts = []

        self.keyboard_height_ratio = 0.4
        if start_ratio is not None and end_ratio is not None:
            self.start_kbd_ratio = start_ratio
            self.end_kbd_ratio = end_ratio
        else:
            self.start_kbd_ratio = START_RATIO
            self.end_kbd_ratio = END_RATIO

    def _estimate_keyboard_corners(self, screen_corners: np.ndarray) -> np.ndarray:
        """
        Estimate keyboard corners from screen corners

        Args:
            screen_corners: 4x2 array [top_left, top_right, bottom_right, bottom_left]

        Returns:
            4x2 array of keyboard corners
        """
        top_left, top_right, bottom_right, bottom_left = screen_corners

        # Keyboard occupies bottom portion of screen
        start_ratio = 1.0 - self.start_kbd_ratio
        end_ratio = self.end_kbd_ratio

        # Interpolate along edges
        kbd_len_left = top_left[1] - bottom_left[1]
        kbd_len_right = top_right[1] - bottom_right[1]

        kbd_top_left_y = top_left[1] - start_ratio * kbd_len_left
        kbd_top_right_y = top_right[1] - start_ratio * kbd_len_right
        kbd_bottom_left_y = bottom_left[1] - end_ratio * kbd_len_left
        kbd_bottom_right_y = bottom_right[1] - end_ratio * kbd_len_right

        kbd_top_left_x = x_on_line(top_left[0], top_left[1], bottom_left[0], bottom_left[1], kbd_top_left_y)
        kbd_top_right_x = x_on_line(top_right[0], top_right[1], bottom_right[0], bottom_right[1], kbd_top_right_y)

        kbd_width_bottom = (bottom_left[0] - bottom_right[0])
        kbd_width_top = (kbd_top_left_x - kbd_top_right_x)

        kbd_top_left_x = kbd_top_left_x + kbd_width_top * HORIZONTAL_RATIO
        kbd_top_right_x = kbd_top_right_x - kbd_width_top * HORIZONTAL_RATIO
        kbd_bottom_left_x = bottom_left[0] + kbd_width_bottom * HORIZONTAL_RATIO
        kbd_bottom_right_x = bottom_right[0] - kbd_width_bottom * HORIZONTAL_RATIO

        kbd_top_left = np.array([kbd_top_left_x, kbd_top_left_y], dtype=np.float32)
        kbd_top_right = np.array([kbd_top_right_x, kbd_top_right_y], dtype=np.float32)
        kbd_bottom_left = np.array([kbd_bottom_left_x, kbd_bottom_left_y], dtype=np.float32)
        kbd_bottom_right = np.array([kbd_bottom_right_x, kbd_bottom_right_y], dtype=np.float32)

        return np.array([
            kbd_top_left,
            kbd_top_right,
            kbd_bottom_right,
            kbd_bottom_left
        ])

    def _get_normalized_corners(self) -> np.ndarray:
        """Get normalized keyboard corners preserving aspect ratio"""
        aspect = self.qwerty_layout.aspect_ratio
        return np.array([
            [0, 0],
            [1, 0],
            [1, aspect],
            [0, aspect]
        ], dtype=np.float32)

    def _compute_homography(self, src_corners: np.ndarray, dst_corners: np.ndarray) -> np.ndarray:
        """Compute homography matrix"""
        H, _ = cv2.findHomography(src_corners, dst_corners)
        return H

    def _transform_point(self, point: Tuple[float, float], H: np.ndarray) -> Tuple[float, float]:
        """Transform point using homography"""
        point_h = np.array([point[0], point[1], 1.0])
        transformed = H @ point_h
        return (transformed[0] / transformed[2], transformed[1] / transformed[2])

    def _key_probability_integral(
            self,
            touch_point: Tuple[float, float],
            key_center: Tuple[float, float],
            key_size: Tuple[float, float],
    ) -> float:
        """
        Integrate exp(-(dx/sigma_x)² /2 - (dy/sigma_y)²/2) over the key's bounding box,
        where sigma_x, sigma_y scale with key size — consistent with the original Gaussian.
        The sqrt(pi/2) * sigma scaling factors are omitted since we normalize anyway.
        """
        X, Y = touch_point
        cx, cy = key_center
        w, h = key_size

        x0, x1 = cx - w / 2, cx + w / 2
        y0, y1 = cy - h / 2, cy + h / 2

        sqrt2 = sqrt(2)

        integral_x = erf((x1 - X) / (sqrt2 * SIGMA_X)) - erf((x0 - X) / (sqrt2 * SIGMA_X))
        integral_y = erf((y1 - Y) / (sqrt2 * SIGMA_Y)) - erf((y0 - Y) / (sqrt2 * SIGMA_Y))

        return integral_x * integral_y

    def _compute_key_probabilities(self, touch_point: Tuple[float, float], touch_number: int, sigma: float):
        """
        Compute probability distribution using anisotropic Gaussian

        Enhanced version: handles cases where touch may be outside keyboard
        by redistributing probability more evenly when uncertainty is high
        """
        probabilities = defaultdict(float)

        if touch_number == 1:
            keyboard_layouts = [self.qwerty_layout]
        elif touch_number == 2:
            keyboard_layouts = [self.qwerty_layout, self.qwerty_shift_layout, self.numbers_symbols_layout]
        else:
            keyboard_layouts = self.keyboard_layouts

        for keyboard_layout in keyboard_layouts:
            for key, key_center, key_size in zip(keyboard_layout.keys, keyboard_layout.key_centers, keyboard_layout.key_sizes):
                prob = self._key_probability_integral(touch_point, key_center, key_size)

                # Handle duplicate keys (average the probability contribution)
                # If 'Shift' appears twice, we assume uniform prior on which one was pressed
                if keyboard_layout.key_counts[key] > 1:
                    prob /= keyboard_layout.key_counts[key]

                # Add to total key probability (Marginalizing over layouts)
                probabilities[key] += prob

        # Normalize to sum to 1
        total_sum = sum(probabilities.values())
        if total_sum > 0:
            for key in probabilities:
                probabilities[key] /= total_sum
        else:
            num_keys = len(probabilities)
            for key in probabilities:
                probabilities[key] = 1 / num_keys

        return probabilities

    def get_touch_point_key_probs(self, screen_corners: np.ndarray, touch_point: Tuple[float, float], touch_number: int,prev_probabilities: dict | None = None, sigma: float = 0.05) -> Dict:
        """
        Detect key press and optionally add to history for refinement

        Args:
            screen_corners: 4x2 array of screen corners
            touch_point: (x, y) pixel coordinates
            sigma: Gaussian std dev for probability
            top_k: Number of candidates to return
            add_to_history: Whether to add this touch to calibration history

        Returns:
            List of (key_label, probability) tuples
        """

        # Get keyboard corners
        kbd_corners = self._estimate_keyboard_corners(screen_corners)

        # Compute homography
        H = self._compute_homography(kbd_corners, self._get_normalized_corners())

        # Transform touch to normalized space
        touch_norm = self._transform_point(touch_point, H)

        self.keystrokes_pts.append(touch_norm)

        # Compute probabilities
        probabilities = self._compute_key_probabilities(touch_norm, touch_number, sigma)

        # sort probabilities
        sorted_probs = dict(sorted(probabilities.items(), key=lambda x: -x[1]))

        return sorted_probs

    def get_keystrokes(self):
        return self.keystrokes_pts

    def set_keybaord_ratios(self, typing_finger_data, predicted_keystrokes, loaded_corners, view, distance):
        """
        Dynamically estimate keyboard position ratios from the observed touch points.

        Computes the relative screen position (0–1) of each predicted keystroke
        along the phone's long axis, then sets start_kbd_ratio and end_kbd_ratio
        to the observed max and min with small distance-dependent corrections.
        This adapts the keyboard region estimate to the specific video without
        needing a pre-calibrated ratio.

        Args:
            typing_finger_data: np.ndarray (num_fingers, num_frames, 2).
            predicted_keystrokes: List of (finger_idx, frame_idx) sorted by frame.
            loaded_corners: np.ndarray (num_frames, 4, 2) of screen corners.
            view: Camera orientation — "front", "side", or "angle".
            distance: Camera distance — "close", "far", or "very far".
        """
        max_ratio, min_ratio = -np.inf, np.inf
        for finger_idx, frame_idx in predicted_keystrokes:
            (x, y) = typing_finger_data[finger_idx][frame_idx]
            screen_corners = loaded_corners[frame_idx]
            top_left, top_right, bottom_right, bottom_left = screen_corners
            if view == "front":
                top_y = y_on_line(top_left[0], top_left[1], top_right[0], top_right[1], x)
                bottom_y = y_on_line(bottom_left[0], bottom_left[1], bottom_right[0], bottom_right[1], x)
                kbd_len = top_y - bottom_y
                ratio = abs(y - bottom_y) / kbd_len
            else:
                top_x = x_on_line(top_left[0], top_left[1], top_right[0], top_right[1], y)
                bottom_x = x_on_line(bottom_left[0], bottom_left[1], bottom_right[0], bottom_right[1], y)
                kbd_len = abs(top_x - bottom_x)
                ratio = abs(x - bottom_x) / kbd_len
            if ratio > max_ratio:
                max_ratio = ratio
            if ratio < min_ratio:
                min_ratio = ratio

        start_correction = 0.05
        end_correction = 0.0
        if distance == "far":
            start_correction = 0
            end_correction = 0.05
        elif distance == "very far":
            start_correction = 0.0
            end_correction = 0.15
        if self.qwerty_layout.use_samsung:
            start_correction = 0.1
            end_correction = -0.1
            global HORIZONTAL_RATIO
            HORIZONTAL_RATIO = -HORIZONTAL_RATIO
        self.start_kbd_ratio = max_ratio + start_correction
        self.end_kbd_ratio = min_ratio + end_correction
        print(f"Start kbd ratio: {self.start_kbd_ratio}, End kbd ratio: {self.end_kbd_ratio}")


def y_on_line(x1, y1, x2, y2, x3):
    """Return the y coordinate on the line through (x1,y1)-(x2,y2) at x=x3."""
    if x2 == x1:
        raise ValueError("Vertical line: y is undefined for a given x")

    m = (y2 - y1) / (x2 - x1)
    y4 = y1 + m * (x3 - x1)
    return y4


def x_on_line(x1, y1, x2, y2, y3):
    """Return the x coordinate on the line through (x1,y1)-(x2,y2) at y=y3."""
    if y2 == y1:
        raise ValueError("Horizontal line: x is undefined for a given y")

    m = (y2 - y1) / (x2 - x1)
    x4 = x1 + (y3 - y1) / m
    return x4


def process_predicted_keystrokes(data_path, typing_finger_data, all_predicted_keystrokes, view="front", distance="close", post_processing=True):
    """
    Post-process predicted keystrokes by detecting and removing backspace presses.

    For each keystroke count variant in all_predicted_keystrokes, computes key
    probabilities and checks whether the backspace key (⌫) is among the top-5
    most likely keys for any touch. If backspace is detected, the preceding
    keystroke is removed and a new entry is added to all_predicted_keystrokes
    at the corrected length.

    Args:
        data_path: Root directory for this video's output data.
        typing_finger_data: np.ndarray (num_fingers, num_frames, 2).
        all_predicted_keystrokes: Dict {num_touches: [(finger_idx, frame_idx), ...]}.
        view: Camera orientation — "front", "side", or "angle".
        distance: Camera distance — "close", "far", or "very far".
        post_processing: If False, returns all_predicted_keystrokes unchanged.

    Returns:
        Updated all_predicted_keystrokes dict (may contain new backspace-corrected entry).
    """
    if not post_processing:
        return all_predicted_keystrokes

    new_predicted_keystrokes = copy.deepcopy(all_predicted_keystrokes)
    loaded_corners, loaded_metadata = load_corners_numpy(data_path)
    for predicted_keystrokes in new_predicted_keystrokes.values():
        predicted_keystrokes.sort(key=lambda x: x[1])
        video_keystroke_probs = VideoKeystrokeProbs()
        video_keystroke_probs.set_keybaord_ratios(typing_finger_data, predicted_keystrokes, loaded_corners, view, distance)
        touch_number = 1
        add_new_keystrokes = False
        valid_keys = []
        for i, (finger_idx, frame_idx) in enumerate(predicted_keystrokes):
            screen_corners = loaded_corners[frame_idx]
            (x, y) = typing_finger_data[finger_idx][frame_idx]
            probs = video_keystroke_probs.get_touch_point_key_probs(screen_corners, (x, y), i+1, sigma=0.05)
            touch_number += 1
            highest_prob_keys = list(probs.keys())[:5]
            if '⌫' in highest_prob_keys and len(valid_keys) > 0:
                add_new_keystrokes = True
                valid_keys.pop()
            else:
                valid_keys.append(i)
        if add_new_keystrokes:
            num_touches = len(valid_keys)
            all_predicted_keystrokes[num_touches] = [predicted_keystrokes[i] for i in valid_keys]
            print("New keystroke added after detecting backspaces:")
            print(f"Predicted touch points : {all_predicted_keystrokes[num_touches]}, number of touches : {num_touches}")

    return all_predicted_keystrokes


def create_video_keystroke_probs(data_path, typing_finger_data, predicted_keystrokes, view="front", distance="close", keyboard_type="gboard"):
    """
    Compute and save per-keystroke key probability distributions for a given touch sequence.

    Dynamically estimates the keyboard region from the touch points (unless view
    is "angle"), then maps each touch to a probability distribution over all keys
    using VideoKeystrokeProbs. Saves results to:
      <data_path>/video_probs/video_probs_data.json   — list of per-touch prob dicts
      <data_path>/video_probs/keystrokes_positions.json — normalized touch coordinates

    Args:
        data_path: Root directory for this video's output data.
        typing_finger_data: np.ndarray (num_fingers, num_frames, 2).
        predicted_keystrokes: List of (finger_idx, frame_idx) sorted by frame_idx.
        view: Camera orientation — "front", "side", or "angle".
        distance: Camera distance — "close", "far", or "very far".
        keyboard_type: Keyboard variant — "gboard", "apple", or "samsung".
    """
    loaded_corners, loaded_metadata = load_corners_numpy(data_path)

    if keyboard_type == "gboard":
        use_gboard = True
        use_apple = False
        use_samsung = False
    elif keyboard_type == "apple":
        use_gboard = False
        use_apple = True
        use_samsung = False
    elif keyboard_type == "samsung":
        use_gboard = False
        use_apple = False
        use_samsung = True
    else:
        use_gboard = True
        use_apple = True
        use_samsung = True
    video_keystroke_probs = VideoKeystrokeProbs(use_gboard, use_apple, use_samsung)
    video_probs = []

    # sort by frame index so touches are in order
    predicted_keystrokes.sort(key=lambda x: x[1])
    print(f"\nPredicted keystrokes sorted: {predicted_keystrokes}\n")

    # Estimate keyboard position dynamically using phone minimum and maximum ratios in comparison to the touch points
    if view != "angle":
        video_keystroke_probs.set_keybaord_ratios(typing_finger_data, predicted_keystrokes, loaded_corners, view, distance)

    touch_number = 1
    prev_probs = None
    for finger_idx, frame_idx in predicted_keystrokes:
        screen_corners = loaded_corners[frame_idx]
        (x, y) = typing_finger_data[finger_idx][frame_idx]
        probs = video_keystroke_probs.get_touch_point_key_probs(screen_corners, (x, y), touch_number,prev_probabilities=prev_probs, sigma=0.05)
        prev_probs = probs
        video_probs.append(probs)
        touch_number += 1

    # Save prob vectors (list of per-frame pruned dicts)
    output_dir = os.path.join(data_path, VIDEO_PROBS_DIR)
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/video_probs_data.json", "w") as f:
        json.dump(video_probs, f, indent=2)
    with open(f"{output_dir}/keystrokes_positions.json", "w") as f:
        json.dump(video_keystroke_probs.get_keystrokes(), f, indent=2)

    print("[DONE] saved video probability data")


def load_video_probs(data_path):
    """
    Load previously saved video keystroke probability distributions.

    Args:
        data_path: Root directory for this video's output data.

    Returns:
        List of per-keystroke dicts mapping key labels to probabilities.
    """
    output_dir = os.path.join(data_path, VIDEO_PROBS_DIR)
    with open(f"{output_dir}/video_probs_data.json", "r") as f:
        video_probs = json.load(f)
    return video_probs
