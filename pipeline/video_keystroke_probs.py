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

        # kbd_horiz_len = ((bottom_left[0] - bottom_right[0]) + (top_left[0] - top_right[0])) / 2
        # horiz_corr = -kbd_horiz_len * HORIZONTAL_RATIO
        #
        # kbd_top_left_y = top_left[1] - start_ratio * kbd_len_left
        # kbd_top_right_y = top_right[1] - start_ratio * kbd_len_right
        # kbd_top_left = np.array([top_left[0]-horiz_corr, kbd_top_left_y], dtype=np.float32)
        # kbd_top_right = np.array([top_right[0]+horiz_corr, kbd_top_right_y], dtype=np.float32)
        # kbd_bottom_left_y = bottom_left[1] - end_ratio * kbd_len_left
        # kbd_bottom_right_y = bottom_right[1] - end_ratio * kbd_len_right
        # kbd_bottom_left = np.array([bottom_left[0]-horiz_corr, kbd_bottom_left_y], dtype=np.float32)
        # kbd_bottom_right = np.array([bottom_right[0]+horiz_corr, kbd_bottom_right_y], dtype=np.float32)

        # -------------------------------------------------------------------------------
        # kbd_width_bottom = (bottom_left[0] - bottom_right[0])
        # kbd_width_top = (top_left[0] - top_right[0])
        #
        # kbd_top_left_y = top_left[1] - start_ratio * kbd_len_left
        # kbd_top_right_y = top_right[1] - start_ratio * kbd_len_right
        # kbd_top_left_x = top_left[0] + kbd_width_top * HORIZONTAL_RATIO
        # kbd_top_right_x = top_right[0] - kbd_width_top * HORIZONTAL_RATIO
        # kbd_top_left = np.array([kbd_top_left_x, kbd_top_left_y], dtype=np.float32)
        # kbd_top_right = np.array([kbd_top_right_x, kbd_top_right_y], dtype=np.float32)
        #
        #
        # kbd_bottom_left_y = bottom_left[1] - end_ratio * kbd_len_left
        # kbd_bottom_right_y = bottom_right[1] - end_ratio * kbd_len_right
        # kbd_bottom_left_x = bottom_left[0] + kbd_width_bottom * HORIZONTAL_RATIO
        # kbd_bottom_right_x = bottom_right[0] - kbd_width_bottom * HORIZONTAL_RATIO
        # kbd_bottom_left = np.array([kbd_bottom_left_x, kbd_bottom_left_y], dtype=np.float32)
        # kbd_bottom_right = np.array([kbd_bottom_right_x, kbd_bottom_right_y], dtype=np.float32)
        # -------------------------------------------------------------------------------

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
        # -------------------------------------------------------------------------------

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
        # pt = np.array([[x, y]], dtype=np.float32)
        # pt_h = cv2.perspectiveTransform(np.array([pt]), H)[0][0]
        # return pt_h.tolist()

    def _inverse_transform_point(self, point: Tuple[float, float],
                                 H: np.ndarray) -> Tuple[float, float]:
        """Inverse transform point"""
        H_inv = np.linalg.inv(H)
        return self._transform_point(point, H_inv)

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

        T = 2 # 2.5
        for keyboard_layout in keyboard_layouts:
            for key, key_center, key_size in zip(keyboard_layout.keys, keyboard_layout.key_centers, keyboard_layout.key_sizes):
                # dx = (touch_point[0] - key_center[0])
                # dy = (touch_point[1] - key_center[1])
                # sigma_x = 0.5 * key_size[0]
                # sigma_y = 0.5 * key_size[1]
                # norm_dx = dx / sigma_x
                # norm_dy = dy / sigma_y
                # dist_sq = norm_dx ** 2 + norm_dy ** 2
                # # prob = np.exp(-0.5*dist_sq)
                # prob = np.exp(-dist_sq / T)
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

    def _compute_key_probabilities2(self, touch_point: Tuple[float, float], touch_number: int, sigma: float):
        """
        Computes probabilities using Temperature-Scaled Softmax.
        """
        # 1. Gather all candidate keys and their distances
        probabilities = defaultdict(float)

        # Define active layouts based on touch number (same as before)
        if touch_number == 1:
            keyboard_layouts = [self.qwerty_layout]
        elif touch_number == 2:
            keyboard_layouts = [self.qwerty_layout, self.qwerty_shift_layout, self.numbers_symbols_layout]
        else:
            keyboard_layouts = self.keyboard_layouts

        # 2. Collect distances for all keys in all active layouts
        T = 2.5
        for keyboard_layout in keyboard_layouts:
            for key, key_center, key_size in zip(keyboard_layout.keys, keyboard_layout.key_centers,keyboard_layout.key_sizes):
                # # Gaussian probability
                # distance_sq = ((touch_point[0] - key_center[0]) ** 2 + (touch_point[1] - key_center[1]) ** 2)
                # prob = np.exp(-distance_sq / (2 * sigma ** 2))

                # # Bivariate Gaussian probability
                # dx = (touch_point[0] - key_center[0])
                # dy = (touch_point[1] - key_center[1])
                # sigma_x = 0.5 * key_size[0]
                # sigma_y = 0.5 * key_size[1]
                # prob = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))

                # # --- ROBUST KERNEL (Cauchy) ---
                # dx = (touch_point[0] - key_center[0])
                # dy = (touch_point[1] - key_center[1])
                # norm_dx = dx / (key_size[0] * 0.5)
                # norm_dy = dy / (key_size[1] * 0.5)
                # dist_sq = norm_dx ** 2 + norm_dy ** 2
                # prob = 1.0 / (1.0 + dist_sq)

                dx = (touch_point[0] - key_center[0])
                dy = (touch_point[1] - key_center[1])
                sigma_x = 0.5 * key_size[0]
                sigma_y = 0.5 * key_size[1]
                norm_dx = dx / sigma_x
                norm_dy = dy / sigma_y
                dist_sq = norm_dx ** 2 + norm_dy ** 2
                #prob = np.exp(-0.5*dist_sq)
                prob = np.exp(-dist_sq/T)
                probabilities[key] += prob

        total_sum = sum(probabilities.values())
        if total_sum > 0:
            for key in probabilities:
                probabilities[key] /= total_sum

        return probabilities

        # sorted_probs = sorted(probabilities.items(), key=lambda x: -x[1])
        # ranks = {}
        # beta = 3.5
        # current_rank = 1
        # prev_prob = None
        #
        # for key, prob in sorted_probs:
        #     if prev_prob is None or prob < prev_prob:
        #         # New (lower) probability → new rank
        #         ranks[key] = current_rank
        #         current_rank += 1
        #     else:
        #         # Same probability → same rank
        #         ranks[key] = current_rank - 1
        #
        #     prev_prob = prob
        #
        # # Convert ranks to weights
        # weights = {k: 1 / (r ** beta) for k, r in ranks.items()}
        #
        # # Normalize weights to sum to 1
        # total = sum(weights.values())
        # weights = {k: v / total for k, v in weights.items()}
        # return weights

    def _compute_layout_probabilities(self, key_probs: dict) -> dict:
        """
        Marginalize key probabilities up to the layout level.
        pL = sum of probabilities of all keys belonging to layout L.
        """
        layout_probs = {}
        for keyboard_layout in self.keyboard_layouts:
            layout_probs[keyboard_layout.layout_type] = sum(
                key_probs.get(k, 0.0) for k in keyboard_layout.keys
            )

        total = sum(layout_probs.values())
        if total > 0:
            layout_probs = {layout: p / total for layout, p in layout_probs.items()}
        return layout_probs

    def _modifier_likely_pressed(self, prev_probabilities: dict) -> bool:
        """
        Return True if either modifier key ('shift' or '?123') had enough
        probability mass in keystroke j to suggest a layout switch.
        We treat both keys as a single "switch keyboard" signal, since they
        are spatially close and ambiguous from touch data alone.
        """
        p_shift = prev_probabilities.get('SHIFT', 0.0)
        p_layout = prev_probabilities.get('?123', 0.0)
        return max(p_shift, p_layout) >= 0.5##self.shift_threshold

    def _compute_key_probabilities_new(
            self,
            touch_point: Tuple[float, float],
            touch_number: int,
            prev_probabilities: dict | None = None,
            sharpening_factor: float = 2.0,
    ) -> dict:
        """
        Compute a probability distribution over keys by integrating an isotropic
        Gaussian over each key's bounding box, then sharpen using layout-transition
        inference from the previous keystroke.

        Args:
            touch_point:        (x, y) of the current touch.
            touch_number:       1-indexed position of this keystroke in the password.
            prev_probabilities: Key→probability dict from keystroke j, used to
                                sharpen keystroke j+1. Pass None for the first keystroke.
            sharpening_factor:  Factor f by which unlikely-layout keys are down-weighted.
        """
        # ------------------------------------------------------------------ #
        # 1. Candidate layouts for this keystroke position                     #
        # ------------------------------------------------------------------ #
        if touch_number == 1:
            keyboard_layouts = [self.qwerty_layout]
        elif touch_number == 2:
            keyboard_layouts = [self.qwerty_layout, self.qwerty_shift_layout,
                                self.numbers_symbols_layout]
        else:
            keyboard_layouts = self.keyboard_layouts  # All 4 layouts

        # ------------------------------------------------------------------ #
        # 2. Score each key via the erf-based Gaussian integral                #
        # ------------------------------------------------------------------ #
        probabilities = defaultdict(float)

        for keyboard_layout in keyboard_layouts:
            for key, key_center, key_size in zip(
                    keyboard_layout.keys, keyboard_layout.key_centers, keyboard_layout.key_sizes
            ):
                prob = self._key_probability_integral(touch_point, key_center, key_size)
                probabilities[key] += prob

        # ------------------------------------------------------------------ #
        # 3. Layout-aware sharpening based on the previous keystroke           #
        # ------------------------------------------------------------------ #
        if prev_probabilities and len(keyboard_layouts) > 1:
            # Identify which layout keystroke j most likely came from
            layout_probs = self._compute_layout_probabilities(prev_probabilities)
            max_layout = max(layout_probs, key=layout_probs.get)

            if self._modifier_likely_pressed(prev_probabilities):
                # A layout-switch key was likely pressed at j →
                # we are leaving max_layout, so down-weight it for j+1
                for keyboard_layout in keyboard_layouts:
                    if keyboard_layout.layout_type == max_layout:
                        for key in keyboard_layout.keys:
                            probabilities[key] /= sharpening_factor
            else:
                # No switch detected → layout likely unchanged, down-weight all others
                for keyboard_layout in keyboard_layouts:
                    if keyboard_layout.layout_type != max_layout:
                        for key in keyboard_layout.keys:
                            probabilities[key] /= sharpening_factor

        # ------------------------------------------------------------------ #
        # 4. Normalize                                                         #
        # ------------------------------------------------------------------ #
        total_sum = sum(probabilities.values())
        for key in probabilities:
            probabilities[key] /= total_sum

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
        #probabilities = self._compute_key_probabilities_new(touch_norm, touch_number, prev_probabilities)

        # sort probabilities
        sorted_probs = dict(sorted(probabilities.items(), key=lambda x: -x[1]))

        return sorted_probs

    def get_keystrokes(self):
        return self.keystrokes_pts

    def set_keybaord_ratios(self, typing_finger_data, predicted_keystrokes, loaded_corners, view, distance):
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
    if x2 == x1:
        raise ValueError("Vertical line: y is undefined for a given x")

    m = (y2 - y1) / (x2 - x1)
    y4 = y1 + m * (x3 - x1)
    return y4


def x_on_line(x1, y1, x2, y2, y3):
    if y2 == y1:
        raise ValueError("Horizontal line: x is undefined for a given y")

    m = (y2 - y1) / (x2 - x1)
    x4 = x1 + (y3 - y1) / m
    return x4


def process_predicted_keystrokes(data_path, typing_finger_data, all_predicted_keystrokes, view="front", distance="close", post_processing=True):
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
            #highest_prob_key = next(iter(probs))
            #if highest_prob_key == '⌫' and len(valid_keys) > 0:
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
    output_dir = os.path.join(data_path, VIDEO_PROBS_DIR)
    with open(f"{output_dir}/video_probs_data.json", "r") as f:
        video_probs = json.load(f)
    return video_probs
