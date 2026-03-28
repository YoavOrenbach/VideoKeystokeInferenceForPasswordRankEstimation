import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
import cv2
import numpy as np
from scipy.signal import find_peaks
import pickle
import os
from tqdm import tqdm

# Configuration
CLIP_LEN = 16  # Number of frames per input (temporal depth)
CROP_SIZE = 56  # R3D standard input size
BATCH_SIZE = 8  # Smaller batch size due to 3D volume
EPOCHS = 10
TOUCH_RADIUS = 1      # Frames around peak to count as Positive (Peak +/- 1)
IGNORE_RADIUS = 4     # Frames around peak to IGNORE (The "Donut hole")
NEGATIVE_PEAK_RADIUS = 4 # 8, 3
ENSEMBLE_SIZE = 5  # Number of models to train
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSIFIER_CKPT = "classifier_ckpt.pth"
CKPT_DIR = "checkpoints"


class KeystrokeVideoDataset(Dataset):
    def __init__(self, video_path, typing_finger_data, true_keypress_peaks, all_peak_indices, mode='train'):
        self.mode = mode
        self.samples = []  # List of (finger_idx, center_frame_idx, label)

        # 1. Load ALL frames into RAM (Fastest for short videos)
        self.frames = []
        cap = cv2.VideoCapture(video_path)
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.frames.append(frame)
        cap.release()
        self.num_frames = len(self.frames)

        # 2. Map Peaks
        # peaks_set for fast lookup
        peaks_set = set([(f, fr) for f, fr in true_keypress_peaks])

        # High prominence lookup (potential missed keystrokes)
        # We store these to AVOID using them as negatives
        risky_negatives = set()
        for peak in all_peak_indices:
            if peak['prominence'] > 0.5:#0.5:  # User defined threshold
                # Mark this and neighbors as risky
                for i in range(-NEGATIVE_PEAK_RADIUS, NEGATIVE_PEAK_RADIUS + 1):
                    risky_negatives.add((peak['finger'], peak['frame'] + i))

        true_keypress_neighbors = set()
        for (f, fr) in peaks_set:
            for i in range(-IGNORE_RADIUS, -TOUCH_RADIUS):
                true_keypress_neighbors.add((f, fr + i))
            for i in range(TOUCH_RADIUS+1, IGNORE_RADIUS+1):
                true_keypress_neighbors.add((f, fr + i))


        # Generate valid samples
        half_window = CLIP_LEN // 2

        for f_idx in range(typing_finger_data.shape[0]):
            for frame_idx in range(half_window, self.num_frames - half_window):
                # Check distance to NEAREST peak for this finger
                # (Optimized for speed: in reality, just check nearby frames)
                is_touch = False
                # Simple check: look at local neighborhood
                for local_i in range(-TOUCH_RADIUS, TOUCH_RADIUS + 1):
                    if (f_idx, frame_idx + local_i) in peaks_set:
                        is_touch = True
                        break

                # --- LABEL LOGIC ---
                if is_touch:
                    label = 1  # Positive
                else:
                    label = 0  # Negative

                # Balancing: If train mode, downsample negatives, and ignore possible missed keypresses
                if mode == 'train' and label == 0:
                    #if random.random() > 0.1: # 10% of negatives so touch every ~10 frames
                    #   continue
                    if (f_idx, frame_idx) in risky_negatives or (f_idx, frame_idx) in true_keypress_neighbors:
                        continue

                # Get center (x,y)
                xy = typing_finger_data[f_idx][frame_idx]
                if xy is None or np.isnan(xy[0]): continue

                self.samples.append({
                    'finger_idx': f_idx,
                    'center_frame': frame_idx,
                    'xy': xy,
                    'label': label
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cx, cy = int(sample['xy'][0]), int(sample['xy'][1])
        center_frame_idx = sample['center_frame']

        # Extract Clip
        start_f = center_frame_idx - (CLIP_LEN // 2)
        end_f = start_f + CLIP_LEN

        clip = []
        for i in range(start_f, end_f):
            # Dynamic Cropping per frame?
            # Ideally yes, but computationally heavy.
            # We assume finger doesn't move massively in 0.5s.
            # We crop around the center frame's coordinate.
            img = self.frames[i]
            h, w, _ = img.shape

            x1 = max(cx - CROP_SIZE // 2, 0)
            y1 = max(cy - CROP_SIZE // 2, 0)
            x2 = min(cx + CROP_SIZE // 2, w)
            y2 = min(cy + CROP_SIZE // 2, h)

            crop = img[y1:y2, x1:x2]
            crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
            clip.append(crop)

        # Convert to Tensor (C, T, H, W)
        # PyTorch Video models expect (Channel, Time, Height, Width)
        clip = np.array(clip)  # (T, H, W, C)
        clip = torch.tensor(clip).permute(3, 0, 1, 2).float() / 255.0  # (C, T, H, W)

        # Normalize (Standard Kinetics-400 mean/std)
        mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
        std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
        clip = (clip - mean) / std

        return clip, torch.tensor(sample['label'], dtype=torch.long)

    def __getitem_x3d__(self, idx):
        sample = self.samples[idx]
        cx, cy = sample['xy']

        # Extract Clip
        start_f = sample['center_frame'] - (CLIP_LEN // 2)
        clip = []
        for i in range(CLIP_LEN):
            # Handle edge cases for frame index
            safe_idx = max(0, min(start_f + i, len(self.frames) - 1))
            img = self.frames[safe_idx]
            h, w, _ = img.shape

            # Crop
            x1 = max(int(cx) - CROP_SIZE // 2, 0)
            y1 = max(int(cy) - CROP_SIZE // 2, 0)
            x2 = min(int(cx) + CROP_SIZE // 2, w)
            y2 = min(int(cy) + CROP_SIZE // 2, h)

            # Resize guarantees 224x224 (in case crop was near edge)
            crop = img[y1:y2, x1:x2]
            crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))

            # Convert BGR -> RGB is done in init, assuming self.frames is RGB
            # To Tensor (C, H, W)
            clip.append(torch.from_numpy(crop).permute(2, 0, 1))

        # Stack T, C, H, W -> C, T, H, W
        final_clip = torch.stack(clip).permute(1, 0, 2, 3).float() / 255.0

        # Norm (X3D / PyTorchVideo constants)
        mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)
        final_clip = (final_clip - mean) / std

        return final_clip, torch.tensor(sample['label'], dtype=torch.long)


def get_model():
    # Load pretrained R3D-18
    weights = R3D_18_Weights.DEFAULT
    model = r3d_18(weights=weights)

    # Modify the final classification layer
    # R3D_18's fc layer is: Linear(in_features=512, out_features=400)
    num_ftrs = model.fc.in_features
    robust_head = nn.Sequential(
        nn.Dropout(p=0.5),  # Drop 50% of features to force robustness
        nn.Linear(num_ftrs, 256),  # Bottleneck layer
        nn.ReLU(),  # Non-linearity
        nn.Dropout(p=0.5),  # Second drop
        nn.Linear(256, 2)  # Final Binary Classification
    )
    model.fc = robust_head #nn.Linear(num_ftrs, 2)

    return model.to(DEVICE)


def get_model_x3d(model_name='x3d_m', dropout_rate=0.5):
    """
    Loads X3D model from PyTorchVideo Hub and modifies head for binary classification.
    """
    # Load pretrained model from Facebook Research Hub
    # 'x3d_m' is the Medium version (Good balance of speed/accuracy)
    # 'x3d_s' is smaller/faster, 'x3d_l' is larger/slower
    model = torch.hub.load('facebookresearch/pytorchvideo', model_name, pretrained=True)

    # X3D Architecture Head Modification
    # The classification block is usually the last one.
    # We inspect the model structure: model.blocks[5] is the detection head.
    # Inside blocks[5], there is a 'proj' layer which is the final Linear.

    # 1. Get input features of the final projection layer
    # Note: Structure might vary slightly by version, but usually it's blocks[5].proj
    prev_layer = model.blocks[5].proj
    in_features = prev_layer.in_features

    # 2. Replace with our binary classifier (2 classes)
    robust_head = nn.Sequential(
        nn.Dropout(p=dropout_rate),  # Drop 50% of features to force robustness
        nn.Linear(in_features, 256),  # Bottleneck layer
        nn.ReLU(),  # Non-linearity
        nn.Dropout(p=dropout_rate),  # Second drop
        nn.Linear(256, 2)  # Final Binary Classification
    )
    model.blocks[5].proj = robust_head #nn.Linear(in_features, 2)

    return model.to(DEVICE)

def train_r3d(video_path, data_path, typing_data, peaks, peak_indices):
    # Create Dataset
    train_ds = KeystrokeVideoDataset(video_path, typing_data, peaks,peak_indices, mode='train')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = get_model()

    # Weighted Loss is still a good idea
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0]).to(DEVICE))  # Weight 3.0 for touches
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    for epoch in range(EPOCHS):  # 5 Epochs is often enough for fine-tuning
        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)  # Output shape (B, 2)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch + 1}: Loss {total_loss / len(train_loader):.4f} Acc {correct / total:.3f}")

    checkpoints_path = os.path.join(data_path, CKPT_DIR)
    os.makedirs(checkpoints_path, exist_ok=True)
    classifier_path = os.path.join(checkpoints_path, CLASSIFIER_CKPT)
    torch.save(model.state_dict(), classifier_path)
    return model


def load_trained_model(data_path):
    checkpoints_path = os.path.join(data_path, CKPT_DIR)
    classifier_path = os.path.join(checkpoints_path, CLASSIFIER_CKPT)
    model = get_model()
    model.load_state_dict(torch.load(classifier_path, map_location=DEVICE))
    return model


def inference_and_nms(model, video_path, typing_finger_data, keystroke_finger_data, data_path):
    # Create Dataset in 'inference' mode (no downsampling, all frames)
    # We pass empty peaks list because we don't have labels
    ds = KeystrokeVideoDataset(video_path, typing_finger_data, [], [], mode='inference')
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    all_probs = []  # Store probability of "Touch" for every sample

    # 1. Collect Probabilities
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            # Apply Softmax to get probabilities (0 to 1)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Class 1 = Touch
            all_probs.extend(probs.cpu().numpy())

    # all_probs is now a flat list of probabilities aligned with ds.samples
    # However, ds.samples might be mixed fingers. We need to separate by finger.

    finger_probs = {}  # {finger_idx: [ (frame_idx, prob), ... ]}

    for i, sample in enumerate(ds.samples):
        f_idx = sample['finger_idx']
        fr_idx = sample['center_frame']
        prob = all_probs[i]

        if f_idx not in finger_probs: finger_probs[f_idx] = []
        finger_probs[f_idx].append((fr_idx, prob))

    # final_touches = []  # List of (finger_idx, frame_idx)
    #
    # # 2. Apply Temporal NMS (Peak Finding) per finger
    # for f_idx, data in finger_probs.items():
    #     # Sort by frame index just to be safe
    #     data.sort(key=lambda x: x[0])
    #
    #     frames = np.array([x[0] for x in data])
    #     probs = np.array([x[1] for x in data])
    #
    #     # Scipy find_peaks is perfect for NMS
    #     # height: minimum probability to consider (e.g., 0.5)
    #     # distance: minimum frames between peaks (e.g., 5 frames)
    #     peaks_indices, _ = find_peaks(probs, height=0.8, distance=5)
    #
    #     for p_idx in peaks_indices:
    #         real_frame = frames[p_idx]
    #         final_touches.append((f_idx, real_frame))
    #
    # print(f"original  touch points : {keystroke_finger_data}")
    # print(f"Predicted touch points : {final_touches}")
    #
    # return final_touches
    scores = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    final_touches = [[] for _ in scores]

    for f_idx, data in finger_probs.items():
        data.sort(key=lambda x: x[0])
        frames = np.array([x[0] for x in data])
        probs = np.array([x[1] for x in data])

        # NMS on the Averaged Signal
        # You can trust the "height" more now.
        # A height of 0.5 means "On average, the models are 50% sure".
        # Usually, for real touches, the ensemble average is > 0.8

        for i, score in enumerate(scores):
            peaks_indices, _ = find_peaks(probs, height=score, distance=5)
            for p_idx in peaks_indices:
                final_touches[i].append((f_idx, frames[p_idx]))

    predicted_keystrokes = {}
    for touches in final_touches:
        num_touches = len(touches)
        predicted_keystrokes[num_touches] = touches

    add_original_touches = True
    if add_original_touches and len(keystroke_finger_data) not in predicted_keystrokes:
        predicted_keystrokes[len(keystroke_finger_data)] = keystroke_finger_data

    print(f"original  touch points : {keystroke_finger_data}, number of touches : {len(keystroke_finger_data)}")
    for num_touches in predicted_keystrokes:
        print(f"Predicted touch points : {predicted_keystrokes[num_touches]}, number of touches : {num_touches}")

    output_dir = os.path.join(data_path, CKPT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/predicted_keystrokes.pkl", 'wb') as file:
        pickle.dump(predicted_keystrokes, file)

    return predicted_keystrokes


# --- HELPER: MIXUP FUNCTION ---
# Implements the Mixup technique described in the paper [cite: 414, 415]
def mixup_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(DEVICE)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_ensemble(video_path, typing_data, peaks, peak_indices):
    ensemble_models = []

    print(f"Starting Ensemble Training (N={ENSEMBLE_SIZE})...")

    for i in range(ENSEMBLE_SIZE):
        print(f"--- Training Model {i + 1}/{ENSEMBLE_SIZE} ---")

        # 1. Create FRESH dataset (Critical for diversity)
        # Because of random.random(), this dataset has different negative samples
        ds = KeystrokeVideoDataset(video_path, typing_data, peaks, peak_indices, mode='train')
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

        # 2. Create FRESH model
        model = get_model()
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]).to(DEVICE)) # , label_smoothing=0.1
        #criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0]).to(DEVICE))  # Weight 3.0 for touches
        #optimizer = optim.AdamW(model.parameters(), lr=1e-4)

        # 3. Train
        model.train()
        for epoch in tqdm(range(EPOCHS)):  # Fast training
            for inputs, labels in loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                # Apply Mixup We mix the video clips and the labels
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels)
                outputs = model(inputs)
                # Calculate loss based on the mix
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

                #loss = criterion(model(inputs), labels)
                loss.backward()
                optimizer.step()

        ensemble_models.append(model)

    print("Ensemble Training Complete.")
    return ensemble_models


def inference_ensemble(models, video_path, data_path, typing_data, keystroke_finger_data):
    # Use mode='inference' (no downsampling, all frames)
    # We pass empty lists for peaks/prominences as we don't have labels here
    ds = KeystrokeVideoDataset(video_path, typing_data, [], [], mode='inference')
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    # Store results: [Num_Samples, Num_Models]
    # We will accumulate probabilities here
    all_probs_per_model = []

    print("Running Inference...")

    # Set all models to eval
    for m in models:
        m.eval()

    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(DEVICE)

            # Get predictions from ALL models for this batch
            batch_probs = []
            for model in models:
                out = model(inputs)
                prob = torch.softmax(out, dim=1)[:, 1]  # Probability of Touch
                batch_probs.append(prob.cpu().numpy())

            # batch_probs shape: [5, Batch_Size]
            # Transpose to [Batch_Size, 5] and store
            batch_probs = np.array(batch_probs).T
            all_probs_per_model.append(batch_probs)

    # Concatenate all batches -> (Total_Frames, 5)
    full_probs_matrix = np.concatenate(all_probs_per_model, axis=0)

    # --- AGGREGATION ---
    # We compute the Mean Probability across the ensemble
    # This smoothens out noise. If 1 model says 0.9 and 4 say 0.0, average is 0.18 (No Touch).
    averaged_probs = np.mean(full_probs_matrix, axis=1)  # (Total_Frames, )

    # --- POST PROCESSING ---
    finger_probs = {}
    for i, sample in enumerate(ds.samples):
        f_idx = sample['finger_idx']
        fr_idx = sample['center_frame']
        p = averaged_probs[i]

        if f_idx not in finger_probs:
            finger_probs[f_idx] = []
        finger_probs[f_idx].append((fr_idx, p))

    scores = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    final_touches = [[] for _ in scores]

    for f_idx, data in finger_probs.items():
        data.sort(key=lambda x: x[0])
        frames = np.array([x[0] for x in data])
        probs = np.array([x[1] for x in data])

        # NMS on the Averaged Signal
        # You can trust the "height" more now.
        # A height of 0.5 means "On average, the models are 50% sure".
        # Usually, for real touches, the ensemble average is > 0.8

        for i, score in enumerate(scores):
            peaks_indices, _ = find_peaks(probs, height=score, distance=5)
            for p_idx in peaks_indices:
                final_touches[i].append((f_idx, frames[p_idx]))

    predicted_keystrokes = {}
    for touches in final_touches:
        num_touches = len(touches)
        predicted_keystrokes[num_touches] = touches

    add_original_touches = True
    if add_original_touches and len(keystroke_finger_data) not in predicted_keystrokes:
        predicted_keystrokes[len(keystroke_finger_data)] = keystroke_finger_data

    print(f"original  touch points : {keystroke_finger_data}, number of touches : {len(keystroke_finger_data)}")
    for num_touches in predicted_keystrokes:
        print(f"Predicted touch points : {predicted_keystrokes[num_touches]}, number of touches : {num_touches}")

    output_dir = os.path.join(data_path, CKPT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/predicted_keystrokes.pkl", 'wb') as file:
        pickle.dump(predicted_keystrokes, file)

    return predicted_keystrokes


def load_predicted_keystrokes(data_path):
    output_dir = os.path.join(data_path, CKPT_DIR)
    with open(f"{output_dir}/predicted_keystrokes.pkl", 'rb') as file:
        predicted_keystrokes = pickle.load(file)
    return predicted_keystrokes
