"""
video_keystroke_probs.py
------------------------
Maps predicted keystroke events to per-key probability distributions.

For each keystroke, the tracked screen corners and fingertip position are used
to (i) dynamically estimate the keyboard region inside the phone, (ii) warp the
touch point into a normalized keyboard template via homography, and (iii) assign
each key a probability equal to the integral of an anisotropic Gaussian,
centered at the touch point, over that key's bounding box. Probabilities are
marginalized across the four QWERTY layout states (lowercase, uppercase,
numbers/symbols, symbols+shift) according to the keystroke index, then
normalized.

Also handles backspace post-processing, which prunes keystroke~j and
keystroke~j-1 whenever the backspace key lands in the top-5 of keystroke~j's
distribution.
"""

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


class VideoKeystrokeProbs:
    """
    Maps fingertip touch positions to per-key probability distributions.

    For each detected keystroke, the screen corners are used to compute a
    homography that projects the touch point into normalized keyboard space.
    A Gaussian integral over each key's bounding box (parameterized by
    sigma_x = gaussian_sigma_const * key_width and
    sigma_y = gaussian_sigma_const * key_height) then gives the probability
    that the touch corresponded to that key. Probabilities are marginalized
    over the applicable keyboard layouts (QWERTY, QWERTY+Shift, Numbers/Symbols,
    Symbols+Shift) — see _compute_key_probabilities for the per-keystroke
    layout-selection rule — and normalized to sum to 1.

    Keyboard area estimation (start_kbd_ratio / end_kbd_ratio) can be set
    dynamically via set_keybaord_ratios() based on the observed touch positions,
    or left at the default values from START_RATIO / END_RATIO.

    Args:
        use_gboard, use_apple, use_samsung: Which keyboard template to load.
        start_ratio, end_ratio: If both given, override the default keyboard
            extent ratios; otherwise START_RATIO / END_RATIO are used and may be
            overwritten later by set_keybaord_ratios().
        gaussian_sigma_const: Coefficient that scales the touch-Gaussian sigma
            relative to the normalized key width/height.
    """
    def __init__(self, use_gboard=True, use_apple=False, use_samsung=False, start_ratio=None, end_ratio=None, gaussian_sigma_const=0.5):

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
        self.sigma_x = gaussian_sigma_const * self.qwerty_layout.kw
        self.sigma_y = gaussian_sigma_const * self.qwerty_layout.kh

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
        Closed-form integral of an anisotropic Gaussian over a key's bounding box.

        The Gaussian is separable, so the double integral factorizes into the
        product of two 1D integrals, each expressible via the error function
        (see Eq.~\\ref{eq:key_erf} in the paper). The sqrt(pi/2) * sigma scaling
        factors are omitted because the resulting per-key scores are
        renormalized to a proper distribution by the caller.

        Args:
            touch_point: (X, Y) of the homography-warped touch in normalized space.
            key_center: (cx, cy) of the key centroid in normalized space.
            key_size: (w, h) key bounding-box dimensions in normalized space.

        Returns:
            Unnormalized probability mass assigned to this key.
        """
        X, Y = touch_point
        cx, cy = key_center
        w, h = key_size

        x0, x1 = cx - w / 2, cx + w / 2
        y0, y1 = cy - h / 2, cy + h / 2

        sqrt2 = sqrt(2)

        integral_x = erf((x1 - X) / (sqrt2 * self.sigma_x)) - erf((x0 - X) / (sqrt2 * self.sigma_x))
        integral_y = erf((y1 - Y) / (sqrt2 * self.sigma_y)) - erf((y0 - Y) / (sqrt2 * self.sigma_y))

        return integral_x * integral_y

    def _compute_key_probabilities(self, touch_point: Tuple[float, float], touch_number: int):
        """
        Compute a normalized per-key probability distribution for a single touch.

        The set of considered layouts grows with the keystroke index, reflecting
        which keyboard states are reachable at that point in the password:
          - touch_number == 1: lowercase QWERTY only.
          - touch_number == 2: lowercase, uppercase (QWERTY+Shift), and numbers/symbols.
          - touch_number >= 3: all four layouts.
        For each considered layout, every key's unnormalized mass is computed
        via _key_probability_integral. Keys that appear more than once in a
        layout (e.g., Shift) are split uniformly across duplicates. Masses are
        summed per key label across layouts (marginalization) and the resulting
        distribution is normalized to sum to 1; if no key received any mass,
        a uniform distribution is returned.

        Args:
            touch_point: (X, Y) touch coordinates in normalized keyboard space.
            touch_number: 1-based keystroke index within the password.

        Returns:
            dict mapping key label → probability.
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

    def get_touch_point_key_probs(self, screen_corners: np.ndarray, touch_point: Tuple[float, float], touch_number: int) -> Dict:
        """
        Compute the per-key probability distribution for a single touch.

        Estimates keyboard corners from the current screen quadrilateral,
        builds the homography to the normalized keyboard template, warps the
        touch point, records it for subsequent ratio estimation, and then
        computes the per-key distribution. Also appends the warped point to
        self.keystrokes_pts.

        Args:
            screen_corners: 4x2 array [top_left, top_right, bottom_right, bottom_left].
            touch_point: (x, y) pixel coordinates in the original frame.
            touch_number: 1-based keystroke index within the password (controls
                which layouts are considered; see _compute_key_probabilities).

        Returns:
            dict mapping key label → probability, sorted in descending order.
        """

        # Get keyboard corners
        kbd_corners = self._estimate_keyboard_corners(screen_corners)

        # Compute homography
        H = self._compute_homography(kbd_corners, self._get_normalized_corners())

        # Transform touch to normalized space
        touch_norm = self._transform_point(touch_point, H)

        self.keystrokes_pts.append(touch_norm)

        # Compute probabilities
        probabilities = self._compute_key_probabilities(touch_norm, touch_number)

        # sort probabilities
        sorted_probs = dict(sorted(probabilities.items(), key=lambda x: -x[1]))

        return sorted_probs

    def get_keystrokes(self):
        """Return the list of homography-warped touch points recorded so far."""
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


def get_used_keyboards(keyboard_type):
    """
    Map a keyboard_type string to the (gboard, apple, samsung) activation flags.

    An unrecognized value activates all three, which the downstream layouts
    can use as a fallback combined template.

    Args:
        keyboard_type: One of "gboard", "apple", "samsung".

    Returns:
        (use_gboard, use_apple, use_samsung) tuple of bools.
    """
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

    return use_gboard, use_apple, use_samsung


def create_video_keystroke_probs(data_path, typing_finger_data, all_predicted_keystrokes,
                                 view="front", distance="close", keyboard_type="gboard", gaussian_sigma_const=0.5):
    """
    Compute per-keystroke probability distributions for every candidate keystroke count.

    For each entry in all_predicted_keystrokes (one list per candidate
    keystroke-count threshold from Step~5 of the pipeline), the predicted
    keystrokes are sorted chronologically, the keyboard region is
    re-estimated from the observed touch points, and per-key probabilities
    are computed for every touch via VideoKeystrokeProbs.

    Args:
        data_path: Root directory for this video's output data.
        typing_finger_data: np.ndarray of shape (num_fingers, num_frames, 2).
        all_predicted_keystrokes: Dict {num_touches: [(finger_idx, frame_idx), ...]}.
        view: Camera orientation — "front", "side", or "angle".
        distance: Camera distance — "close", "far", or "very far".
        keyboard_type: Keyboard variant — "gboard", "apple", or "samsung".
        gaussian_sigma_const: Coefficient scaling the touch-Gaussian sigma
            relative to the normalized key width/height.

    Returns:
        Dict {num_touches: [per_touch_probability_dict, ...]} mirroring the
        structure of all_predicted_keystrokes.
    """
    loaded_corners, loaded_metadata = load_corners_numpy(data_path)
    use_gboard, use_apple, use_samsung = get_used_keyboards(keyboard_type)
    video_keystroke_probs = VideoKeystrokeProbs(use_gboard, use_apple, use_samsung, gaussian_sigma_const=gaussian_sigma_const)
    all_video_probs = {}
    for keystrokes_len, predicted_keystrokes in all_predicted_keystrokes.items():
        video_probs = []
        predicted_keystrokes.sort(key=lambda x: x[1])
        # Estimate keyboard position dynamically using phone minimum and maximum ratios in comparison to the touch points
        if view != "angle":
            video_keystroke_probs.set_keybaord_ratios(typing_finger_data, predicted_keystrokes, loaded_corners, view, distance)
        touch_number = 1
        for finger_idx, frame_idx in predicted_keystrokes:
            screen_corners = loaded_corners[frame_idx]
            (x, y) = typing_finger_data[finger_idx][frame_idx]
            probs = video_keystroke_probs.get_touch_point_key_probs(screen_corners, (x, y), touch_number)
            video_probs.append(probs)
            touch_number += 1
        all_video_probs[keystrokes_len] = video_probs

    return all_video_probs


def handle_backspace(all_predicted_keystrokes, all_video_probs, post_processing=True):
    """
    Detect likely backspace presses and produce a corrected keystroke sequence.

    For every candidate keystroke-count list, iterate through the per-touch
    probability dicts in order. Whenever the backspace key (⌫) appears among
    the top-5 most-probable keys for touch~j (j > 0), interpret it as the
    user erasing the previous character: drop both touch~j (the backspace
    itself) and touch~j-1 (the erroneous character). The resulting shorter
    sequence is added as a NEW entry in the returned dicts under the
    length-after-correction key, preserving the originals so downstream
    code can run parallel attacks over both variants.

    Args:
        all_predicted_keystrokes: Dict {num_touches: [(finger_idx, frame_idx), ...]}.
        all_video_probs: Dict {num_touches: [per_touch_probability_dict, ...]}.
        post_processing: If False, return the inputs unchanged.

    Returns:
        (processed_predicted_keystrokes, processed_video_probs) — both dicts,
        extended (not replaced) with backspace-corrected variants.
    """
    if not post_processing:
        return all_predicted_keystrokes, all_video_probs

    processed_predicted_keystrokes = copy.deepcopy(all_predicted_keystrokes)
    processed_video_probs = copy.deepcopy(all_video_probs)
    for keystrokes_len in all_predicted_keystrokes:
        predicted_keystrokes = all_predicted_keystrokes[keystrokes_len]
        video_probs = all_video_probs[keystrokes_len]
        valid_keys = []
        add_new_keystrokes = False
        for i, probs in enumerate(video_probs):
            highest_prob_keys = list(probs.keys())[:5]
            if '⌫' in highest_prob_keys and len(valid_keys) > 0:
                add_new_keystrokes = True
                valid_keys.pop()
            else:
                valid_keys.append(i)

        if add_new_keystrokes:
            num_touches = len(valid_keys)
            processed_predicted_keystrokes[num_touches] = [predicted_keystrokes[i] for i in valid_keys]
            processed_video_probs[num_touches] = [video_probs[i] for i in valid_keys]
            print("New keystroke added after detecting backspaces:")
            print(f"Predicted touch points : {processed_predicted_keystrokes[num_touches]}, number of touches : {num_touches}")

    return processed_predicted_keystrokes, processed_video_probs


def save_attack_video_prob(data_path, typed_password_len, all_video_probs):
    """
    Persist the video probability distributions for the matching password length.

    Args:
        data_path: Root directory for this video's output data.
        typed_password_len: The true typed-sequence length; used as a key into
            all_video_probs.
        all_video_probs: Dict {num_touches: [per_touch_probability_dict, ...]}.
    """
    output_dir = os.path.join(data_path, VIDEO_PROBS_DIR)
    os.makedirs(output_dir, exist_ok=True)
    password_video_probs = all_video_probs[typed_password_len]
    with open(f"{output_dir}/video_probs_data.json", "w") as f:
        json.dump(password_video_probs, f, indent=2)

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
