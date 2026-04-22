"""
rank_password.py
----------------
Computes password rank estimates by combining video and a-priori probabilities.

Loads the a-priori distribution and the per-keystroke video probabilities,
constructs probability matrices for the typed password length, and uses the
ESrank algorithm to estimate how many guesses an attacker would need under
three probability models: prior-only, video-only, and the Bayesian conflation
of both. Results are saved to <data_path>/ranks/ranks_map.pkl.
"""

import pickle
import os
import numpy as np
import math
from PESrank import PESrank
from pipeline.video_keystroke_probs import save_attack_video_prob, load_video_probs
from pipeline.aprior_password_probs import convert_password_to_typed_password, load_aprior_probs_dist, initialize_keyboard_layouts

OUT_DIR_PATH = "ranks"
MAX_RANK = 10e31  # More than 100 bits uncrackable
GUESSES_PER_SECOND = 1e10

def dict_to_vector(prob_dict, token_to_idx, num_tokens):
    """
    Converts a dictionary {'a': 0.1, 'b': 0.9} to a fixed-size numpy array
    aligned with ALL_TOKENS.
    """
    vec = np.zeros(num_tokens, dtype=np.float64)
    for key, prob in prob_dict.items():
        if key in token_to_idx:
            idx = token_to_idx[key]
            vec[idx] = prob
        # else: Handle unknown keys if necessary (e.g., log a warning)
    return vec


def distribution_to_matrix(prob_dist, token_to_idx, num_tokens):
    """
    Convert a list of per-position probability dicts to a (L, V) numpy matrix.

    Args:
        prob_dist: List of L dicts mapping key labels to probabilities.
        token_to_idx: Dict mapping key label → column index.
        num_tokens: Total vocabulary size V.

    Returns:
        np.ndarray of shape (L, V) where L is the password length.
    """
    num_rows = len(prob_dist)

    # Initialize the matrix P
    prob_matrix = np.zeros((num_rows, num_tokens), dtype=np.float64)

    for i in range(num_rows):
        # 1. Convert disparate dicts to aligned vectors
        prob_matrix[i] = dict_to_vector(prob_dist[i], token_to_idx, num_tokens)

    return prob_matrix


def norm_and_sort_matrix(prob_matrix):
    """
    Row-normalize a probability matrix and sort each row in descending order.

    Required by ESrank, which expects rows to be normalized distributions
    sorted from most probable to least probable.

    Args:
        prob_matrix: np.ndarray of shape (L, V).

    Returns:
        Row-normalized, column-sorted np.ndarray of shape (L, V).
    """
    prob_matrix /= np.sum(prob_matrix, axis=1, keepdims=True)
    prob_matrix = np.sort(prob_matrix, axis=1)[:, ::-1]

    return prob_matrix


def compute_password_rank(data_path, all_predicted_keystrokes, all_video_probs, password, aprior_path, pesrank_path, b, gamma, keyboard_type="gboard"):
    """
    Compute and save prior, video, and conflated password rank estimates.

    Steps:
      1. (Optional) If a trained PESrank model path is provided, compute a
         PESrank-based rank; otherwise record MAX_RANK as a placeholder.
      2. Load the a-priori distribution and convert the plaintext password
         into the typed-sequence form (expanding shifts and layout switches).
         If the resulting length is absent from either the a-priori
         distribution or the predicted keystrokes, abort the attack.
      3. Persist the matching-length entry of all_video_probs and reload it
         to obtain per-keystroke video probability dicts.
      4. Build (L, V) probability matrices for both the video and a-priori
         distributions and conflate them by element-wise multiplication
         followed by row-normalization.
      5. Compute the true-password likelihood under each matrix, then sort
         each matrix row in descending order as ESrank requires.
      6. Invoke ESrank to obtain prior, video, and conflated ranks. Multiply
         the video and conflated ranks by the number of parallel candidate
         keystroke-count variants to reflect the cost of the attacker's
         length uncertainty.
      7. Log bits and crack time, and save a ranks dict to
         <data_path>/ranks/ranks_map.pkl.

    Args:
        data_path: Root directory for this video's output data.
        all_predicted_keystrokes: Dict {num_touches: [(finger_idx, frame_idx), ...]}.
        all_video_probs: Dict {num_touches: [per_touch_probability_dict, ...]}.
        password: The plaintext password string being evaluated.
        aprior_path: Path to the pre-computed a-priori distribution .pkl file.
        pesrank_path: Path to a trained PESrank model (empty string to skip).
        b: B parameter for the ESrank algorithm.
        gamma: Gamma parameter for the ESrank algorithm.
        keyboard_type: Keyboard variant — "gboard", "apple", or "samsung".
    """
    # 1. Prepare directory to save rank results
    output_dir = os.path.join(data_path, OUT_DIR_PATH)
    os.makedirs(output_dir, exist_ok=True)

    # 2. Compute PESrank probability and rank
    if pesrank_path:
        pesrankprob = PESrank.get_pesrank_prob(password, pesrank_path)
        pesrank = PESrank.get_esrank(P=None, password_len=len(password), password_probs=pesrankprob, gamma=gamma, b=b, use_config=True)
    else:
        pesrank = MAX_RANK

    # 3. Load A-prior probability distribution and check typed password is valid
    aprior_probs_dist = load_aprior_probs_dist(aprior_path)
    token_to_idx, num_tokens = initialize_keyboard_layouts(keyboard_type)
    typed_password = convert_password_to_typed_password(password)
    typed_password_len = len(typed_password)
    print(f"\nTyped password length: {typed_password_len}, typed password: {typed_password}")
    if typed_password_len not in aprior_probs_dist or typed_password_len not in all_predicted_keystrokes:
        print("Invalid video password length - attack has failed!")
        return

    # 4. Get video probabilities of the typed password
    save_attack_video_prob(data_path, typed_password_len, all_video_probs)
    video_probs = load_video_probs(data_path)

    # 5. Get pre-computed A-prior probabilities and the video probabilities for the typed password
    aprior_probs = aprior_probs_dist[typed_password_len].password_keys_dicts

    # 6. Create distribution matrices and conflate video with a-prior probabilities
    video_matrix = distribution_to_matrix(video_probs, token_to_idx, num_tokens)
    aprior_matrix = distribution_to_matrix(aprior_probs, token_to_idx, num_tokens)
    conflated_matrix = aprior_matrix * video_matrix
    conflated_matrix /= np.sum(conflated_matrix, axis=1, keepdims=True)

    # 7. Compute real key probabilities and compute the final rank for the video and conflation probabilities
    aprior_password_prob = 1
    video_password_prob = 1
    conflated_password_prob = 1
    for i, key in enumerate(typed_password):
        token_idx = token_to_idx[key]
        aprior_password_prob *= float(aprior_matrix[i][token_idx])
        video_password_prob *= float(video_matrix[i][token_idx])
        conflated_password_prob *= float(conflated_matrix[i][token_idx])

    aprior_matrix = np.sort(aprior_matrix, axis=1)[:, ::-1]
    video_matrix = np.sort(video_matrix, axis=1)[:, ::-1]
    conflated_matrix = np.sort(conflated_matrix, axis=1)[:, ::-1]

    aprior_rank = PESrank.get_esrank(P=aprior_matrix, password_len=typed_password_len, password_probs=aprior_password_prob, gamma=gamma, b=b, use_config=False)
    video_rank = PESrank.get_esrank(P=video_matrix, password_len=typed_password_len, password_probs=video_password_prob, gamma=gamma, b=b, use_config=False)
    conflated_rank = PESrank.get_esrank(P=conflated_matrix, password_len=typed_password_len, password_probs=conflated_password_prob, gamma=gamma, b=b, use_config=False)

    # Multiply the ranks by the length of all_predicted_keystrokes to account for multi-password length attacks
    video_rank *= len(all_predicted_keystrokes)
    conflated_rank *= len(all_predicted_keystrokes)

    print("\n" + "=" * 60)
    print("Attack results:")
    print("=" * 60)
    print(f"| Rank             | Prior: {aprior_rank} | Video: {video_rank} | Conflated: {conflated_rank} |")
    print(f"| Bits             | Prior: {math.log2(aprior_rank)} | Video: {math.log2(video_rank)} | Conflated: {math.log2(conflated_rank)}")
    print(f"| Crack time [sec] | Prior: {aprior_rank/GUESSES_PER_SECOND} | Video: {video_rank/GUESSES_PER_SECOND} | Conflated: {conflated_rank/GUESSES_PER_SECOND}")
    print("=" * 60 + "\n")

    ranks_map = {"pes_rank": pesrank, "prior_rank": aprior_rank, "video_rank": video_rank, "conflated_rank": conflated_rank}
    with open(f'{output_dir}/ranks_map.pkl', 'wb') as f:
        pickle.dump(ranks_map, f)
