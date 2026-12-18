# Watch and Crack: Password Inference from Smart-Glasses Video

**Yoav Orenbach and Avishai Wool** · ACM CCS 2026

[[Paper](https://dl.acm.org/doi/10.1145/3830454.3846551)] [[Full version (arXiv)](https://arxiv.org/abs/2609.06539)]

This repository contains the research code for the paper above. If you use it in your work, please [cite the paper](#citation).

A research system that infers smartphone passwords from video recordings of a user typing. By combining computer-vision-based keystroke detection with a-priori password statistics, the system estimates how many guesses an attacker would need to crack the observed password — quantifying the real-world security reduction caused by video surveillance.

---

## Overview

The attack pipeline processes a video of someone typing on a smartphone and outputs three password rank estimates:

| Rank | Description |
|------|-------------|
| **Prior Rank** | Password strength based on population statistics alone (baseline) |
| **Video Rank** | Password strength as estimated from video evidence alone |
| **Conflated Rank** | Bayesian fusion of prior statistics and video evidence (primary result) |

Ranks are expressed in bits of entropy (log₂ of the number of guesses required).

### Pipeline Stages

1. **Smartphone Tracking** — The smartphone screen is segmented and tracked across frames using SAM 3 with the `"cell phone"` concept prompt, and a per-frame screen quadrilateral is extracted from each mask.
2. **Initial Hand Tracking** — Initial fingertip positions are obtained via MediaPipe Hands, with Lucas-Kanade optical flow bridging frames where MediaPipe fails.
3. **Sub-Pixel Finger Tracking** — SAM 3 refines finger localization to sub-pixel precision using a generic `"fingers"` concept prompt. Overlapping same-finger masks are merged, fingertips are extracted as the max-y point, and matched to the corresponding MediaPipe+optical-flow points from Step 2.
4. **Touch Estimation** — Candidate keypress events are identified from the fingertip signal using peak detection and GMM-based prominence thresholding, combined with deceleration and screen-bounds checks.
5. **Keystroke Classification** — An ensemble of five R3D-18 networks is trained on pseudo-labeled touch events and then scanned over the full video; multiple score thresholds produce several candidate keystroke-count variants.
6. **Video Probability Mapping** — The keyboard region inside the phone is dynamically estimated from the observed touch points, and per-key probabilities are computed via a Gaussian-integral model marginalized across all applicable keyboard layouts and keyboard configurations.
7. **Backspace Post-Processing** — When backspace appears among the top-5 keys for a touch, that touch and the preceding one are removed; both the original and corrected sequences are retained for parallel attacks.
8. **Password Ranking** — The ESrank algorithm estimates the password rank using prior, video, and conflated probability distributions.

---

## Requirements

### System

- **OS**: Windows 11 (tested; other platforms may work)
- **GPU**: NVIDIA RTX 3080 Ti or equivalent (CUDA 12.1 required)
- **Python**: 3.11
- **Git**: Required to install the CLIP dependency from source

### Python Dependencies

Install all dependencies with:

```bash
pip install -r requirements.txt
```

PyTorch must be installed with CUDA 12.1 support. If not already handled by `requirements.txt`, run:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### SAM3 Model Weights (Required — Manual Download)

The SAM3 segmentation model weights (`sam3.pt`) are **not included** in this repository due to access restrictions.

To obtain the weights:

1. Visit the SAM3 model page on [Hugging Face](https://huggingface.co/facebook/sam3)
2. Request access to the model weights (approval required)
3. Once approved, download `sam3.pt`
4. Place the file at `utils/sam3.pt` (or pass a custom path via `--sam3-model-path`)

All other required assets are included:
- `utils/hand_landmarker.task` — MediaPipe hand landmark model
- `utils/a_prior_probs/aprior_probs_data_weakpass_4.pkl` — Pre-computed a-priori password distribution (Gboard)
- `utils/a_prior_probs/aprior_probs_data_weakpass_4_apple.pkl` — Pre-computed a-priori distribution (iOS)
- `utils/a_prior_probs/aprior_probs_data_weakpass_4_samsung.pkl` — Pre-computed a-priori distribution (Samsung)

---

## Usage

### 1. Run the Full Attack Pipeline

Processes a video from start to finish and outputs the three password ranks.

```bash
python3 main.py --video-path <path/to/video.mp4> --password <password>
```

**Quick start** (uses default arguments, runs on the included sample video):

```bash
python3 main.py
```

**Example** (explicit arguments):

```bash
python3 main.py --video-path videos/example/p0_com11_Supording00.mp4 --password Supording00
```

**All arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--video-path` | `videos/example/p0_com11_Supording00.mp4` | Path to the input video |
| `--password` | `Supording00` | The password being typed in the video |
| `--data-dir` | `evaluation/data` | Directory for intermediate and output data |
| `--num-hands` | `2` | Number of hands visible in the video |
| `--fingertips` | `thumb index` | Finger(s) to track: one or more of `thumb`, `index`, `middle`, `ring`, `pinky` |
| `--mediapipe-model-path` | `utils/hand_landmarker.task` | Path to MediaPipe hand landmark model |
| `--sam3-model-path` | `utils/sam3.pt` | Path to SAM3 model weights |
| `--aprior-path` | `utils/a_prior_probs/aprior_probs_data_weakpass_4.pkl` | Path to pre-computed a-priori distribution |
| `--pesrank-trianed-path` | *(empty)* | Path to a trained PESrank model; leave empty to skip PESrank |
| `--esrank-b` | `14` | B parameter for the ESrank algorithm |
| `--esrank-gamma` | `1.09` | Gamma parameter for the ESrank algorithm |
| `--distance` | `close` | Camera distance: `close`, `far`, `very far` |
| `--view` | `front` | Camera angle: `front`, `side`, `angle` |
| `--keyboard-type` | `gboard` | Keyboard type: `gboard`, `apple`, `samsung` |
| `--post-process` | `True` | Enable backspace post-processing |
| `--use-sam-pts` | `True` | Use SAM3 points instead of MediaPipe points |
| `--gaussian-sigma-const` | `0.5` | Gaussian probability sigma coefficient |

**Output:** Ranks are printed to stdout and saved to `<data-dir>/<video-name>/ranks/ranks_map.pkl`.

---

### 2. Generate A-Prior Password Distribution

Computes a per-position key probability distribution from a password corpus for a given keyboard type. Use this to add support for new corpora or keyboard layouts.

```bash
python3 -m pipeline.aprior_password_probs \
    --corpus-path <path/to/corpus.txt> \
    --keyboard-type <gboard|apple|samsung> \
    --aprior-dir utils/a_prior_probs \
    --aprior-name <output_filename.pkl>
```

**Example:**

```bash
python3 -m pipeline.aprior_password_probs \
    --corpus-path data/passwords/rockyou.txt \
    --keyboard-type apple \
    --aprior-dir utils/a_prior_probs \
    --aprior-name aprior_probs_apple.pkl
```

**All arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--corpus-path` | *(required)* | Path to the plaintext password corpus (one password per line) |
| `--keyboard-type` | `gboard` | Keyboard type: `gboard`, `apple`, `samsung` |
| `--aprior-dir` | `../utils/a_prior_probs` | Directory to save the output `.pkl` file |
| `--aprior-name` | `aprior_probs_data_weakpass_4.pkl` | Filename for the saved distribution |

The resulting `.pkl` file can then be passed to `main.py` via `--aprior-path`.

---

### 3. Reproduce Paper Results and Plots

Generates all evaluation figures from the paper by loading pre-saved rank results.

```bash
cd evaluation
python3 evaluate_ranks.py
```

This script must be run from the `evaluation/` directory, as it uses relative paths to locate rank data. It produces the following plots, saved under `evaluation/results/`:

| Plot                                      | Description                                                 |
|-------------------------------------------|-------------------------------------------------------------|
| Human-chosen password strength            | Prior vs. video vs. conflated ranks across common passwords |
| Password-manager-chosen password strength | Same comparison for randomly generated passwords            |
| Backspace test                            | Attack robustness when the user presses backspace           |
| Distance test                             | Attack effectiveness at varying camera distances (0.8m–3m)  |
| Height test                               | Attack effectiveness at varying camera heights (10cm–90cm)  |
| Angle test                                | Attack effectiveness at 0°, 45°, and 90° viewing angles     |
| Phone comparison (human-chosen)           | Conflated ranks across Pixel 10, iPhone 16, and Galaxy A53  |
| Phone comparison (password-manager-chosen)| Same comparison for generated passwords                     |
| Attack success rate                       | Per-user and per-password pipeline completion rates         |
| Keyboard ratio ablation                   | Effect of keyboard area estimation on rank accuracy         |
| Gaussian sigma coefficient analysis       | Effect of changing the coefficient of the Gaussian sigma    |

> **Note:** This script reads from pre-saved `ranks_map.pkl` files under `evaluation/data/`. Results are only reproducible if the corresponding rank data has been generated by running the full pipeline on the paper's dataset.

---

## Project Structure

```
.
├── main.py                          # Entry point: full pipeline
├── requirements.txt                 # Python dependencies
├── pipeline/
│   ├── run.py                       # Pipeline orchestration
│   ├── keyboard_tracker.py          # SAM3-based phone/keyboard detection
│   ├── keyboard_layout.py           # Keyboard layout definitions
│   ├── hand_tracking.py             # MediaPipe hand landmark collection
│   ├── finger_tracking.py           # SAM3 finger segmentation & tracking
│   ├── touch_estimator.py           # Keystroke peak detection
│   ├── keystroke_classifier.py      # R3D-18 ensemble training & inference
│   ├── video_keystroke_probs.py     # Touch-to-key probability mapping
│   ├── rank_password.py             # ESrank integration & rank output
│   └── aprior_password_probs.py     # A-priori distribution generation
├── PESrank/                         # Password rank estimation algorithm
├── evaluation/
│   ├── evaluate_ranks.py            # Result plotting for the paper
│   └── data/                        # Per-video rank outputs
├── utils/
│   ├── hand_landmarker.task         # MediaPipe model (included)
│   ├── sam3.pt                      # SAM3 weights (download separately)
│   ├── a_prior_probs/               # Pre-computed distributions (included)
│   └── crop_video.py                # Automatically crop video around hand points
└── videos/
    └── example/                     # Sample videos for quick testing
```

---

## Citation

If you use this code, or build upon it in your research, please cite our paper:

> Yoav Orenbach and Avishai Wool. 2026. Watch and Crack: Password Inference from Smart-Glasses Video. In *Proceedings of the 2026 ACM SIGSAC Conference on Computer and Communications Security (CCS '26)*, 2940–2954. https://doi.org/10.1145/3830454.3846551

```bibtex
@inproceedings{10.1145/3830454.3846551,
author = {Orenbach, Yoav and Wool, Avishai},
title = {Watch and Crack: Password Inference from Smart-Glasses Video},
year = {2026},
isbn = {9798400728716},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3830454.3846551},
doi = {10.1145/3830454.3846551},
abstract = {Typing passwords on smartphones in public places exposes users to video-based side-channel attacks, in which an adversary records the typing session and reconstructs the entered password by analyzing finger movements. Prior video-based keystroke inference attacks have targeted free-form text on tablets, numeric PINs, pattern locks, and passwords under unrealistically simplified conditions. In this paper we present the first general video-based keystroke inference attack pipeline that recovers rule-based alphanumeric passwords from smartphone QWERTY keyboards, covering all four keyboard layouts, and requiring no assumptions about the victim or their device. Our pipeline uses the built-in camera of the popular Meta Ray-Ban smart glasses to record a victim typing a password on a smartphone in a public setting. It tracks the device and typing fingertips at sub-pixel resolution, predicts keystrokes via a self-supervised ensemble of neural networks, dynamically estimates the on-screen keyboard layout, and computes per-key probability distributions. These video-derived probabilities are then combined with prior password-typing distributions based on 2.19 billion leaked passwords to estimate the rank, and therefore the crack time, of the observed password. We evaluate our pipeline via a user study, against passwords that adhere to a typical enterprise password policy, including both human-chosen and password-manager-chosen random passwords. Users typed naturally, some using two thumbs and some using the index finger. With our video side channel, human-chosen passwords of up to 16 characters can be cracked in hours to days, and password-manager-chosen random passwords of up to 13 characters can be cracked in under an hour on a modern GPU, reducing password entropy by up to 60 bits relative to the prior baseline. For human-chosen passwords, combining video evidence with prior statistics yields an additional statistically significant reduction of approximately 20 bits compared to either source alone. The attack succeeds at distances up to 1.8 m, across diverse attacker-victim postures (seated or standing) and viewing angles (from frontal to side-profile), and generalizes across three popular smartphones (Google Pixel 10, iPhone 16, and Samsung Galaxy A53).},
booktitle = {Proceedings of the 2026 ACM SIGSAC Conference on Computer and Communications Security},
pages = {2940–2954},
numpages = {15},
keywords = {keystroke inference, password security, video analysis, smart glasses},
location = {The Hague, Netherlands},
series = {CCS '26}
}
```
