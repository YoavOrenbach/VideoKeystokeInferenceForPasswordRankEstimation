import torch
from ultralytics import YOLO
import os
import tempfile
from sam2.sam2_video_predictor import SAM2VideoPredictor
import cv2
import numpy as np
import warnings
from ultralytics.models.sam import SAM3VideoSemanticPredictor
warnings.filterwarnings('ignore')

SMARTPHONE_TRACKING_DIR = "smartphone_tracking"


class SmartphoneTrackerSAM2:
    def __init__(self,
                 sam2_checkpoint="facebook/sam2-hiera-large",
                 yolo_model="yolo11n.pt",
                 confidence_threshold=0.5,
                 use_sam2=True):
        """
        Initialize the smartphone tracker with SAM2 and YOLO.

        Args:
            sam2_checkpoint: SAM2 model identifier (e.g., "facebook/sam2-hiera-large")
            yolo_model: YOLO model size (yolov8n.pt, yolov8s.pt, etc.)
            confidence_threshold: Minimum confidence for detections
            use_sam2: Whether to use SAM2 (if available) or fall back to detector only
        """
        print("Initializing models...")

        # Initialize YOLO for smartphone detection
        self.yolo = YOLO(yolo_model)
        self.confidence_threshold = confidence_threshold

        # Initialize SAM2 for video segmentation
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        self.use_sam2 = use_sam2
        self.sam2_predictor = None

        if self.use_sam2:
            self.sam2_predictor = SAM2VideoPredictor.from_pretrained(
                sam2_checkpoint,
                device=self.device
            )
        else:
            print("Using YOLO-only tracking mode")

        self.inference_state = None
        self.video_segments = {}

        self.smoothed_corners = None

    def detect_smartphone_yolo(self, frame):
        """
        Detect smartphone using YOLO.
        Returns the best detection box or None.
        """
        results = self.yolo(frame, verbose=False)

        # Cell phone class in COCO is 67
        best_box = None
        best_conf = 0

        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls) == 67:  # cell phone class
                    conf = float(box.conf)
                    if conf > best_conf and conf > self.confidence_threshold:
                        best_box = box.xyxy[0].cpu().numpy()
                        best_conf = conf

        return best_box, best_conf

    def box_to_points(self, box):
        """Convert bounding box to center point and size for SAM2."""
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Return point prompt for SAM2
        point = np.array([[center_x, center_y]], dtype=np.float32)
        label = np.array([1], dtype=np.int32)  # 1 = positive point

        # Also return box prompt
        box_prompt = np.array([x1, y1, x2, y2], dtype=np.float32)

        return point, label, box_prompt

    def get_corners_from_mask(self, mask):
        """
        Extract 4 corners from the segmentation mask.
        Returns corners in order: top-left, top-right, bottom-right, bottom-left.
        """
        # Ensure mask is uint8
        mask_uint8 = (mask * 255).astype(np.uint8) if mask.dtype != np.uint8 else mask

        # Find contours
        contours, _ = cv2.findContours(
            mask_uint8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # Get the largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        # # Approximate the contour to a polygon
        # epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        # approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        #
        # # If we have 4 points, great! Otherwise, use minimum area rectangle
        # if len(approx) == 4:
        #     corners = approx.reshape(4, 2)
        # else:
        #     hull = cv2.convexHull(largest_contour)
        #     peri = 0.02 * cv2.arcLength(hull, True)
        #     approx2 = cv2.approxPolyDP(hull, peri, True)
        #     if len(approx2) == 4:
        #         corners = approx2.reshape(4, 2)
        #     else:
        #         # Get minimum area rectangle
        #         rect = cv2.minAreaRect(largest_contour)
        #         corners = cv2.boxPoints(rect)

        rect = cv2.minAreaRect(largest_contour)
        corners = cv2.boxPoints(rect)

        # Sort corners: top-left, top-right, bottom-right, bottom-left
        corners = self.sort_corners(corners)

        if corners is not None:
            if self.smoothed_corners is None:
                self.smoothed_corners = corners
            else:
                alpha = 0.6
                self.smoothed_corners = alpha * corners + (1 - alpha) * self.smoothed_corners

        return self.smoothed_corners

    def sort_corners(self, corners):
        """Sort corners in consistent order."""
        # Sort by y-coordinate
        corners = corners[corners[:, 1].argsort()]

        # Top two points
        top = corners[:2]
        top = top[top[:, 0].argsort()]  # Sort by x

        # Bottom two points
        bottom = corners[2:]
        bottom = bottom[bottom[:, 0].argsort()]  # Sort by x

        # Return in order: TL, TR, BR, BL
        #return np.array([top[0], top[1], bottom[1], bottom[0]])

        # For front view the order is inverted, hence:
        return np.array([bottom[1], bottom[0], top[0], top[1]])

        # For side view from the right:
        #return np.array([top[0], top[1], bottom[1], bottom[0]])

    def calculate_mask_confidence(self, mask, prev_mask):
        """
        Calculate confidence in the current mask based on previous mask.
        Returns a score between 0 and 1.
        """
        if prev_mask is None:
            return 1.0

        # Calculate IoU (Intersection over Union)
        intersection = np.logical_and(mask, prev_mask).sum()
        union = np.logical_or(mask, prev_mask).sum()

        if union == 0:
            return 0.0

        iou = intersection / union
        return iou

    def track_video_sam2(self, video_path, output_path=None, show_visualization=True):
        """
        Track smartphone through video using SAM2 video predictor.
        """

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

        # SAM2 requires frames as JPEG files in a directory
        # Create temporary directory for frames
        temp_dir = tempfile.mkdtemp()
        frame_dir = os.path.join(temp_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)

        print("Extracting frames for SAM2...")
        frames = []
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Save frame as JPEG
            frame_path = os.path.join(frame_dir, f"{frame_idx:06d}.jpg")
            cv2.imwrite(frame_path, frame)
            frames.append(frame)
            frame_idx += 1

        cap.release()
        print(f"Extracted {len(frames)} frames")

        # Initialize SAM2 inference state
        print("Initializing SAM2 inference state...")
        inference_state = self.sam2_predictor.init_state(video_path=frame_dir)

        # Find first frame where smartphone is detected
        print("Searching for smartphone in video frames...")
        detection_frame_idx = None
        detection_box = None
        detection_conf = 0

        for idx, frame in enumerate(frames):
            box, conf = self.detect_smartphone_yolo(frame)
            if box is not None:
                detection_frame_idx = 0
                detection_box = box
                detection_conf = conf
                print(f"Detected smartphone in frame {idx} with confidence {conf:.2f}")
                break

        if detection_frame_idx is None:
            print("Please select the smartphone on the screen and press ENTER.")
            roi = cv2.selectROI("Select Smartphone", frames[0], fromCenter=False, showCrosshair=True)
            cv2.destroyWindow("Select Smartphone")
            # Get the 4 corners of the ROI
            (x, y, w, h) = roi
            roi_corners_master = np.array([x, y, x + w, y + h], dtype=np.float32)

            detection_frame_idx = 0
            detection_box = roi_corners_master

        video_segments = {}

        if detection_box is not None:
            # Add prompts to SAM2 for the detection frame
            point, label, box_prompt = self.box_to_points(detection_box)

            # Add the box prompt to SAM2
            _, out_obj_ids, out_mask_logits = self.sam2_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=detection_frame_idx,
                obj_id=1,  # Object ID for the smartphone
                box=box_prompt,
            )

            print("Running SAM2 video propagation...")
            # Propagate through the video
            for out_frame_idx, out_obj_ids, out_mask_logits in self.sam2_predictor.propagate_in_video(inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
        else:
            print("Warning: Could not detect smartphone in any frame. Results will have no detections.")

        print("SAM2 propagation complete! Processing results...")

        # Setup video writer if output requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        results = []

        for frame_idx in range(len(frames)):
            frame = frames[frame_idx]

            frame_result = {
                'frame_idx': frame_idx,
                'corners': None,
                'mask': None,
                'method': 'no_detection',
                'confidence': 0.0
            }

            # Get mask from SAM2 results
            if frame_idx in video_segments and 1 in video_segments[frame_idx]:
                mask = video_segments[frame_idx][1][0]  # Get first mask channel
                frame_result['mask'] = mask
                frame_result['method'] = 'sam2'
                frame_result['confidence'] = 1.0

                # Extract corners from mask
                corners = self.get_corners_from_mask(mask)
                frame_result['corners'] = corners
            elif detection_frame_idx is not None and frame_idx < detection_frame_idx:
                # Before first detection
                frame_result['method'] = 'before_detection'
                frame_result['confidence'] = 0.0

            results.append(frame_result)

            # Visualization
            if show_visualization or output_path:
                vis_frame = frame.copy()

                # Draw mask
                if frame_result['mask'] is not None:
                    mask_overlay = np.zeros_like(vis_frame)
                    mask_overlay[:, :, 1] = (frame_result['mask'] * 255).astype(np.uint8)  # Green channel
                    vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_overlay, 0.3, 0)

                # Draw corners
                if frame_result['corners'] is not None:
                    corners = frame_result['corners'].astype(np.int32)

                    # Draw corners as circles
                    for i, corner in enumerate(corners):
                        cv2.circle(vis_frame, tuple(corner), 8, (0, 255, 255), -1)
                        cv2.putText(vis_frame, str(i), tuple(corner + 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                    # Draw smartphone outline
                    cv2.polylines(vis_frame, [corners], True, (0, 255, 0), 2)

                # Draw info
                method_display = frame_result['method']
                if frame_result['method'] == 'before_detection':
                    method_display = 'Waiting for detection...'
                elif frame_result['method'] == 'no_detection':
                    method_display = 'No detection'

                info_text = f"Frame: {frame_idx}/{total_frames} | Method: {method_display} | Conf: {frame_result['confidence']:.2f}"
                cv2.putText(vis_frame, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if show_visualization:
                    cv2.imshow('Smartphone Tracking', vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                if out:
                    out.write(vis_frame)

            if (frame_idx + 1) % 30 == 0:
                print(f"Processed {frame_idx + 1}/{total_frames} frames")

        # Cleanup
        if out:
            out.release()
        if show_visualization:
            cv2.destroyAllWindows()

        # Clean up temporary directory
        import shutil
        shutil.rmtree(temp_dir)

        print(f"\nTracking complete! Processed {len(frames)} frames")
        print(f"Successfully tracked in {sum(1 for r in results if r['corners'] is not None)} frames")

        return results

    def track_video_yolo_only(self, video_path, output_path=None, show_visualization=True):
        """
        Track smartphone using YOLO detections only (fallback method).
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Setup video writer if output requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        results = []
        frame_idx = 0
        last_valid_mask = None
        frames_without_detection = 0
        max_interpolation_frames = 30

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_result = {
                'frame_idx': frame_idx,
                'corners': None,
                'mask': None,
                'method': None,
                'confidence': 0.0
            }

            # Try to detect smartphone
            box, conf = self.detect_smartphone_yolo(frame)

            if box is not None:
                # Create mask from bounding box
                mask = np.zeros((height, width), dtype=np.uint8)
                x1, y1, x2, y2 = map(int, box)
                mask[y1:y2, x1:x2] = 1

                # Check if this is consistent with previous tracking
                mask_conf = self.calculate_mask_confidence(mask, last_valid_mask)

                if mask_conf > 0.3:
                    last_valid_mask = mask
                    frames_without_detection = 0
                    frame_result['mask'] = mask
                    frame_result['method'] = 'yolo_detection'
                    frame_result['confidence'] = conf
                else:
                    # Detection is inconsistent, keep previous mask
                    frame_result['mask'] = last_valid_mask
                    frame_result['method'] = 'previous_mask'
                    frame_result['confidence'] = 0.5
            elif last_valid_mask is not None:
                # Use last known mask
                mask = last_valid_mask
                frames_without_detection += 1

                frame_result['mask'] = mask
                frame_result['method'] = 'interpolated'
                frame_result['confidence'] = max(0, 1.0 - frames_without_detection / max_interpolation_frames)
            else:
                frame_result['method'] = 'no_detection'
                frames_without_detection += 1

            # Extract corners from mask
            if frame_result['mask'] is not None:
                corners = self.get_corners_from_mask(frame_result['mask'])
                frame_result['corners'] = corners

            results.append(frame_result)

            # Visualization
            if show_visualization or output_path:
                vis_frame = frame.copy()

                # Draw mask
                if frame_result['mask'] is not None:
                    mask_overlay = np.zeros_like(vis_frame)
                    mask_overlay[:, :, 1] = frame_result['mask'] * 255
                    vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_overlay, 0.3, 0)

                # Draw corners
                if frame_result['corners'] is not None:
                    corners = frame_result['corners'].astype(np.int32)

                    for i, corner in enumerate(corners):
                        cv2.circle(vis_frame, tuple(corner), 8, (0, 255, 255), -1)
                        cv2.putText(vis_frame, str(i), tuple(corner + 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                    cv2.polylines(vis_frame, [corners], True, (0, 255, 0), 2)

                info_text = f"Frame: {frame_idx} | Method: {frame_result['method']} | Conf: {frame_result['confidence']:.2f}"
                cv2.putText(vis_frame, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if show_visualization:
                    cv2.imshow('Smartphone Tracking', vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                if out:
                    out.write(vis_frame)

            frame_idx += 1

            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames")

        # Cleanup
        cap.release()
        if out:
            out.release()
        if show_visualization:
            cv2.destroyAllWindows()

        print(f"\nTracking complete! Processed {frame_idx} frames")
        print(f"Successfully tracked in {sum(1 for r in results if r['corners'] is not None)} frames")

        return results

    def track_video(self, video_path, output_path=None, show_visualization=True):
        """
        Track smartphone through video. Uses SAM2 if available, otherwise YOLO only.
        """
        if self.use_sam2:
            print("Using SAM2 video tracking (best quality, handles occlusions)")
            return self.track_video_sam2(video_path, output_path, show_visualization)
        else:
            print("Using YOLO-only tracking (faster, but struggles with occlusions)")
            return self.track_video_yolo_only(video_path, output_path, show_visualization)


class SmartphoneTrackerSAM3:
    def __init__(self,
                 sam3_model="sam3.pt",
                 confidence_threshold=0.25,
                 use_half_precision=True,
                 vid_stride=1,
                 view="front"):
        """
        Initialize the smartphone tracker with SAM3.

        Args:
            sam3_model: Path to SAM3 model weights (download from HuggingFace after approval)
            confidence_threshold: Minimum confidence for detections
            use_half_precision: Use FP16 for faster inference (requires GPU)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        print("Initializing SAM3 tracker...")
        self.vid_stride = vid_stride
        self.view = view

        # Initialize SAM3 video predictor with configuration
        self.overrides = dict(
            conf=confidence_threshold,
            task="segment",
            mode="predict",
            model=sam3_model,
            device=self.device,
            half=use_half_precision,
            vid_stride=self.vid_stride,
            save=False,
            exist_ok=True)

        self.predictor = SAM3VideoSemanticPredictor(overrides=self.overrides)
        print("SAM3 video predictor initialized successfully!")

        self.smoothed_corners = None

    def get_corners_from_bbox(self, xyxy_box):
        """
        Extract 4 corners from axis-aligned bounding box.
        Less accurate than mask-based corners for tilted phones.

        Args:
            xyxy_box: [x1, y1, x2, y2] format

        Returns:
            corners: 4x2 array in order TL, TR, BR, BL
        """
        x1, y1, x2, y2 = xyxy_box
        corners = np.array([
            [x2, y2],  # Top-left
            [x1, y2],  # Top-right
            [x1, y1],  # Bottom-right
            [x2, y1]  # Bottom-left
        ], dtype=np.float32)
        return corners

    def get_corners_from_mask(self, mask):
        """
        Extract 4 corners from the segmentation mask.
        Returns corners in order: top-left, top-right, bottom-right, bottom-left.
        """
        # 1. Ensure mask is uint8
        mask_uint8 = (mask * 255).astype(np.uint8) if mask.dtype != np.uint8 else mask

        # 2. Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # 3. Get the largest contour and its Convex Hull
        # The Hull simplifies the shape, removing concave noise (like fingers overlapping the edge)
        largest_contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(largest_contour)

        # 4. Iterative Approximation to find exactly 4 points
        # We loop through epsilon values to find the "sweet spot" where the shape is a Quadrilateral
        corners = None
        peri = cv2.arcLength(hull, True)

        # Iterate epsilon from 0.01 to 0.10 (1% to 10% of perimeter)
        for eps_factor in np.linspace(0.01, 0.10, 20):
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
            if len(approx) == 4:
                corners = approx.reshape(4, 2)
                break

        # 5. Fallback: If iterative approach failed to find 4 points
        if corners is None:
            # Fallback A: Use minAreaRect (Geometric fit) - less accurate for perspective but robust
            rect = cv2.minAreaRect(hull)
            corners = cv2.boxPoints(rect)

            # Fallback B (Optional but often better for perspective):
            # If the shape is roughly rect, grab the extrema points on the hull.
            # This preserves perspective better than minAreaRect but can be noisy on rounded corners.
            # (Stick to Fallback A for stability if the loop fails).

        # 6. Sort and Smooth
        corners = self.sort_corners(corners)

        if corners is not None:
            if self.smoothed_corners is None:
                self.smoothed_corners = corners
            else:
                # Low-pass filter for temporal stability
                alpha = 0.6
                self.smoothed_corners = alpha * corners + (1 - alpha) * self.smoothed_corners

        return self.smoothed_corners
    def sort_corners(self, corners):
        """Sort corners in consistent order."""
        # Sort by y-coordinate
        corners = corners[corners[:, 1].argsort()]

        # Top two points
        top = corners[:2]
        top = top[top[:, 0].argsort()]  # Sort by x

        # Bottom two points
        bottom = corners[2:]
        bottom = bottom[bottom[:, 0].argsort()]  # Sort by x

        # Return in order: TL, TR, BR, BL
        #return np.array([top[0], top[1], bottom[1], bottom[0]])

        if self.view == "front":  # Facing the camera
            # For front view the order is inverted, hence:
            min_top = min(top[0][1], top[1][1])
            min_bottom = min(bottom[0][1], bottom[1][1])
            top[0][1] = min_top
            top[1][1] = min_top
            bottom[0][1] = min_bottom
            bottom[1][1] = min_bottom
            return np.array([bottom[1], bottom[0], top[0], top[1]])
        elif self.view == "side":  # 90 Degrees from the camera
            # For side view:
            # min_top = min(bottom[0][0], top[0][0])
            # min_bottom = min(bottom[1][0], bottom[1][0])
            # bottom[0][0] = min_top
            # top[0][0] = min_top
            # top[1][0] = min_bottom
            # bottom[1][0] = min_bottom
            return np.array([bottom[0], top[0], top[1], bottom[1]])
        elif self.view == "angle":  # 45 Degrees from the camera
            # For 45 degrees:
            return np.array([bottom[1], bottom[0], top[0], top[1]])

    def interpolate_corners(self, corners_list, frame_indices, total_frames):
        """
        Interpolate corners for frames that weren't processed due to vid_stride.
        Ensures ALL frames have corner values by:
        - Interpolating between detected frames
        - Extrapolating before first detection (uses first valid corners)
        - Extrapolating after last detection (uses last valid corners)

        Args:
            corners_list: List of corner arrays from processed frames
            frame_indices: List of frame indices that were actually processed
            total_frames: Total number of frames in video

        Returns:
            Full array of corners for all frames (with interpolation/extrapolation)
        """
        # Create full array
        full_corners = np.full((total_frames, 4, 2), np.nan, dtype=np.float32)

        # Fill in the tracked frames
        for corners, idx in zip(corners_list, frame_indices):
            if corners is not None:
                full_corners[idx] = corners

        # Interpolate missing frames
        if self.vid_stride > 1:
            valid_indices = [i for i, idx in enumerate(frame_indices) if corners_list[i] is not None]

            if len(valid_indices) >= 1:
                # Get valid frame indices and their corners
                valid_frames = [frame_indices[i] for i in valid_indices]
                valid_corners = np.array([corners_list[i] for i in valid_indices])

                first_valid = valid_frames[0]
                last_valid = valid_frames[-1]

                if len(valid_indices) >= 2:
                    # Interpolate for each corner and each coordinate
                    for corner_idx in range(4):
                        for coord_idx in range(2):
                            # Get valid data points
                            x = np.array(valid_frames)
                            y = valid_corners[:, corner_idx, coord_idx]

                            # Interpolate for all frames
                            all_frames = np.arange(total_frames)
                            interpolated = np.interp(all_frames, x, y)

                            # Fill ALL frames (including before first and after last)
                            full_corners[:, corner_idx, coord_idx] = interpolated
                else:
                    # Only one valid detection - use it for all frames
                    for frame_idx in range(total_frames):
                        full_corners[frame_idx] = valid_corners[0]

        return full_corners

    def track_video(self, video_path, output_path=None, show_visualization=True,
                    text_prompt="cell phone", use_bbox_corners=False, interpolate_skipped_frames=True):
        """
        Track smartphone through video using SAM3 with text prompt.

        Args:
            video_path: Path to input video
            output_path: Optional path to save output video
            show_visualization: Whether to display frames during processing
            text_prompt: Text description of object to track (default: "cell phone")

        Returns:
            List of dictionaries containing frame info, masks, and corners
        """
        print(f"Tracking '{text_prompt}' in video: {video_path}")

        # Get video properties first
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
        if self.vid_stride > 1:
            print(f"Processing every {self.vid_stride} frames (tracking {total_frames // self.vid_stride} frames)")
            if interpolate_skipped_frames:
                print(f"Will interpolate corners for skipped frames")

        # Setup video writer if output requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Run SAM3 prediction with text prompt
        print(f"Running SAM3 with text prompt: '{text_prompt}'...")

        # SAM3 returns a generator of results
        sam3_results = self.predictor(
            source=video_path,
            text=[text_prompt],  # Text prompt for cell phone
            stream=True
        )

        results = []
        frame_idx = 0
        processed_corners = []  # Store corners from processed frames
        processed_indices = []  # Store which frames were processed

        for sam3_result in sam3_results:
            frame_result = {
                'frame_idx': frame_idx,
                'corners': None,
                'mask': None,
                'method': 'sam3_text_prompt',
                'confidence': 0.0
            }

            # Get the original frame
            frame = sam3_result.orig_img

            # Extract masks from SAM3 result
            if sam3_result.masks is not None and len(sam3_result.masks) > 0:
                # SAM3 can return multiple instances - we'll take the one with highest confidence
                masks_data = sam3_result.masks.data  # tensor of masks

                if len(sam3_result.boxes) > 0:
                    # Get confidence scores
                    confidences = sam3_result.boxes.conf.cpu().numpy()
                    best_idx = np.argmax(confidences)

                    # Get the best mask
                    mask = masks_data[best_idx].cpu().numpy()
                    confidence = float(confidences[best_idx])

                    frame_result['mask'] = mask
                    frame_result['confidence'] = confidence

                    # Extract corners - two methods available
                    if use_bbox_corners:
                        # Method 1: Use bounding box corners (faster, less accurate)
                        bbox = sam3_result.boxes.xyxy[best_idx].cpu().numpy()
                        corners = self.get_corners_from_bbox(bbox)
                    else:
                        # Method 2: Extract from mask (slower, more accurate)
                        corners = self.get_corners_from_mask(mask)

                    frame_result['corners'] = corners
                else:
                    # No boxes (shouldn't happen, but handle gracefully)
                    mask = masks_data[0].cpu().numpy()
                    frame_result['mask'] = mask
                    frame_result['confidence'] = 0.5

                    corners = self.get_corners_from_mask(mask)
                    frame_result['corners'] = corners
            else:
                # No detection in this frame
                frame_result['method'] = 'no_detection'

            # Store for interpolation
            processed_corners.append(frame_result['corners'])
            processed_indices.append(frame_idx)

            results.append(frame_result)

            # Visualization
            if show_visualization or output_path:
                vis_frame = frame.copy()

                # Draw mask
                if frame_result['mask'] is not None:
                    mask_overlay = np.zeros_like(vis_frame)
                    mask_uint8 = (frame_result['mask'] * 255).astype(np.uint8) if frame_result['mask'].dtype != np.uint8 else frame_result['mask']
                    mask_overlay[:, :, 1] = mask_uint8  # Green channel
                    vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_overlay, 0.3, 0)

                # Draw corners
                if frame_result['corners'] is not None:
                    corners = frame_result['corners'].astype(np.int32)

                    # Draw corners as circles
                    for i, corner in enumerate(corners):
                        cv2.circle(vis_frame, tuple(corner), 8, (0, 255, 255), -1)
                        cv2.putText(vis_frame, str(i), tuple(corner + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                    # Draw smartphone outline
                    cv2.polylines(vis_frame, [corners], True, (0, 255, 0), 2)

                # Draw info
                info_text = f"Frame: {frame_idx}/{total_frames} | SAM3: '{text_prompt}' | Conf: {frame_result['confidence']:.2f}"
                cv2.putText(vis_frame, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if show_visualization:
                    cv2.imshow('SAM3 Smartphone Tracking', vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                if out:
                    out.write(vis_frame)

            frame_idx += self.vid_stride

            if frame_idx % (30 * self.vid_stride) == 0:
                print(f"Processed {frame_idx}/{total_frames} frames")

        # Interpolate corners for skipped frames if vid_stride > 1
        if self.vid_stride > 1 and interpolate_skipped_frames:
            print("Interpolating corners for skipped frames...")
            interpolated_corners = self.interpolate_corners(processed_corners, processed_indices, total_frames)

            # Create results for ALL frames
            full_results = []
            for f_idx in range(total_frames):
                if f_idx in processed_indices:
                    # Use the tracked result
                    result_idx = processed_indices.index(f_idx)
                    full_results.append(results[result_idx])
                else:
                    # Create interpolated result
                    full_results.append({
                        'frame_idx': f_idx,
                        'corners': interpolated_corners[f_idx] if not np.all(np.isnan(interpolated_corners[f_idx])) else None,
                        'mask': None,
                        'method': 'interpolated',
                        'confidence': 0.0})

            results = full_results
            print(f"Interpolated corners for {total_frames - len(processed_indices)} frames")
        # Cleanup
        if out:
            out.release()
        if show_visualization:
            cv2.destroyAllWindows()

        print(f"\nTracking complete! Processed {frame_idx} frames")
        print(f"Successfully tracked in {sum(1 for r in results if r['corners'] is not None)} frames")

        return results

def results_to_numpy(results):
    """
    Convert tracking results to numpy array of corner coordinates.

    Args:
        results: List of tracking results from track_video()

    Returns:
        corners_array: numpy array of shape (num_frames, 4, 2)
                      Each frame has 4 corners (TL, TR, BR, BL) with (x, y) coordinates
                      Frames without detection will have NaN values
        metadata: Dictionary with additional information (method, confidence per frame)
    """
    num_frames = len(results)

    # Initialize array with NaN (for frames without detection)
    corners_array = np.full((num_frames, 4, 2), np.nan, dtype=np.float32)

    # Store metadata
    metadata = {
        'methods': [],
        'confidences': [],
        'frame_indices': []
    }

    for result in results:
        frame_idx = result['frame_idx']
        metadata['frame_indices'].append(frame_idx)
        metadata['methods'].append(result['method'])
        metadata['confidences'].append(result['confidence'])

        if result['corners'] is not None:
            corners_array[frame_idx] = result['corners']

    return corners_array, metadata


def save_corners_numpy(corners_array, metadata, data_path):
    """
    Save corner tracking results to numpy npz file.

    Args:
        corners_array: numpy array from results_to_numpy()
        metadata: metadata dictionary from results_to_numpy()
        data_path: output file data path
    """
    filepath = f"{data_path}/{SMARTPHONE_TRACKING_DIR}/corners_tracking.npz"
    np.savez(
        filepath,
        corners=corners_array,
        methods=np.array(metadata['methods'], dtype=object),
        confidences=np.array(metadata['confidences'], dtype=np.float32),
        frame_indices=np.array(metadata['frame_indices'], dtype=np.int32)
    )
    print(f"Corner tracking data saved to {filepath}")


def load_corners_numpy(data_path):
    """
    Load corner tracking results from numpy npz file.

    Args:
        data_path: input file data path

    Returns:
        corners_array: numpy array of shape (num_frames, 4, 2)
        metadata: dictionary with methods, confidences, frame_indices
    """
    filepath = f"{data_path}/{SMARTPHONE_TRACKING_DIR}/corners_tracking.npz"
    data = np.load(filepath, allow_pickle=True)

    corners_array = data['corners']
    metadata = {
        'methods': data['methods'].tolist(),
        'confidences': data['confidences'],
        'frame_indices': data['frame_indices']
    }

    print(f"Loaded corner tracking data from {filepath}")
    print(f"Shape: {corners_array.shape}")
    print(f"Frames with valid tracking: {np.sum(~np.isnan(corners_array[:, 0, 0]))}")

    return corners_array, metadata


def track_smartphone(video_path, data_path, view="front", distance="close", use_sam3=True, sam3_model_path="sam3.pt"):

    # Initialize tracker
    if use_sam3:
       tracker = SmartphoneTrackerSAM3(
           sam3_model=sam3_model_path,  # Make sure this file exists
           confidence_threshold=0.25,
           use_half_precision=True,  # Set to False if no GPU
           vid_stride=10,
           view=view
       )
    else:
        tracker = SmartphoneTrackerSAM2(
            sam2_checkpoint="facebook/sam2-hiera-large",  # or "facebook/sam2-hiera-small" for faster
            yolo_model="yolo11l.pt",  # yolov8s.pt is good balance of speed/accuracy
            confidence_threshold=0.4,
            use_sam2=True  # Set to False to use YOLO-only mode
        )

    # Track video
    output_dir = os.path.join(data_path, SMARTPHONE_TRACKING_DIR)
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir + "/tracked_smartphone.mp4"

    use_bbox_corners = False
    # if distance == "far":
    #     use_bbox_corners = True

    if use_sam3:
        results = tracker.track_video(
            video_path=video_path,
            output_path=output_path,
            show_visualization=True,
            text_prompt="cell phone",  # Simple text prompt!
            use_bbox_corners=use_bbox_corners,
            interpolate_skipped_frames=True  # Interpolate corners for frames between tracked frames
        )
    else:
        results = tracker.track_video(video_path=video_path, output_path=output_path, show_visualization=True)

    # Convert results to numpy array
    corners_array, metadata = results_to_numpy(results)

    print(f"\nCorners array shape: {corners_array.shape}")
    print(f"Format: (num_frames={corners_array.shape[0]}, 4 corners, 2 coordinates (x,y))")

    # Save to numpy file
    save_corners_numpy(corners_array, metadata, data_path)

    # Calculate tracking statistics
    total_frames = len(results)
    tracked_frames = sum(1 for r in results if r['corners'] is not None)
    print(f"\nTracking Statistics:")
    print(f"Total frames: {total_frames}")
    print(f"Successfully tracked: {tracked_frames} ({100 * tracked_frames / total_frames:.1f}%)")
