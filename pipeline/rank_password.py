import pickle
import os
import numpy as np
from PESrank import PESrank
from pipeline.video_keystroke_probs import create_video_keystroke_probs, load_video_probs
from pipeline.aprior_password_probs import convert_password_to_typed_password, load_aprior_probs_dist, initialize_keyboard_layouts

OUT_DIR_PATH = "ranks"
MAX_RANK = 10e31  # More than 100 bits uncrackable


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
    num_rows = len(prob_dist)

    # Initialize the matrix P
    prob_matrix = np.zeros((num_rows, num_tokens), dtype=np.float64)

    for i in range(num_rows):
        # 1. Convert disparate dicts to aligned vectors
        prob_matrix[i] = dict_to_vector(prob_dist[i], token_to_idx, num_tokens)

    return prob_matrix


def norm_and_sort_matrix(prob_matrix):
    prob_matrix /= np.sum(prob_matrix, axis=1, keepdims=True)
    prob_matrix = np.sort(prob_matrix, axis=1)[:, ::-1]

    return prob_matrix


def compute_password_rank(typing_finger_data, all_predicted_keystrokes, password, aprior_path, pesrank_path, b, gamma,
                          data_path, view="front", distance="close", keyboard_type="gboard"):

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

    # 4. Compute video probabilities of the typed password
    predicted_keystrokes = all_predicted_keystrokes[typed_password_len]
    create_video_keystroke_probs(data_path, typing_finger_data, predicted_keystrokes, view, distance, keyboard_type)

    # 5. Get pre-computed A-prior probabilities and the video probabilities for the typed password
    aprior_probs = aprior_probs_dist[typed_password_len].password_keys_dicts
    video_probs = load_video_probs(data_path)

    # 6. Get video matrix and conflate video with a-prior probabilities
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
    print(f"PESRank: {pesrank}, prior rank {aprior_rank}, video rank {video_rank}, conflated rank: {conflated_rank}")

    ranks_map = {"pes_rank": pesrank, "prior_rank": aprior_rank, "video_rank": video_rank, "conflated_rank": conflated_rank}
    with open(f'{output_dir}/ranks_map.pkl', 'wb') as f:
        pickle.dump(ranks_map, f)
