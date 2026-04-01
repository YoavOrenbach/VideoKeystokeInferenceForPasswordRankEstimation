"""
aprior_password_probs.py
------------------------
Builds and stores a-priori per-position key probability distributions from a
password corpus.

For each password in the corpus, convert_password_to_typed_password() expands
the plaintext characters into the actual sequence of key presses needed on a
physical keyboard (inserting layout-switch tokens such as "?123" and "SHIFT").
The resulting token sequences are aggregated into per-length, per-position
frequency tables and normalized to probabilities.

Pre-computed distributions for Gboard and Samsung are included in
utils/a_prior_probs/. Run this module directly to generate distributions for
a new corpus or keyboard type.
"""

from pipeline.keyboard_layout import Layout, QwertyKeyboardLayout, QwertyShiftKeyboardLayout, NumbersSymbolsKeyboardLayout, SymbolsShiftKeyboardLayout
import pickle
import os
import time
import argparse


QWERTY_LAYOUT = QwertyKeyboardLayout()
QWERTY_SHIFT_LAYOUT = QwertyShiftKeyboardLayout()
NUMBERS_SYMBOL_LAYOUT = NumbersSymbolsKeyboardLayout()
SYMBOLS_SHIFT_LAYOUT = SymbolsShiftKeyboardLayout()
KEYS_QWERTY = set(QWERTY_LAYOUT.get_keys())
KEYS_QWERTY_SHIFT = set(QWERTY_SHIFT_LAYOUT.get_keys())
KEYS_NUMBERS_SYMBOL = set(NUMBERS_SYMBOL_LAYOUT.get_keys())
KEYS_SYMBOLS_SHIFT = set(SYMBOLS_SHIFT_LAYOUT.get_keys())
ALL_KEYBOARD_KEYS = (KEYS_QWERTY | KEYS_QWERTY_SHIFT | KEYS_NUMBERS_SYMBOL | KEYS_SYMBOLS_SHIFT)
ALL_TOKENS = sorted(list(ALL_KEYBOARD_KEYS))
TOKEN_TO_IDX = {token: i for i, token in enumerate(ALL_TOKENS)}
IDX_TO_TOKEN = {i: token for token, i in TOKEN_TO_IDX.items()}
NUM_TOKENS = len(ALL_TOKENS)


def get_char_layout(char):
    """Helper to find which layout a char belongs to strictly."""
    # Note: Priorities matter here.
    layout = Layout.QWERTY
    if char in KEYS_QWERTY:
        layout = Layout.QWERTY
    elif char in KEYS_QWERTY_SHIFT:
        layout = Layout.QWERTY_SHIFT
    elif char in KEYS_NUMBERS_SYMBOL:
        layout = Layout.NUMBERS_SYMBOLS
    elif char in KEYS_SYMBOLS_SHIFT:
        layout = Layout.SYMBOLS_SHIFT
    return layout


def convert_password_to_typed_password(password: str) -> list:
    typed_password = []
    current_layout = Layout.QWERTY
    for key in password:

        # 1. Check if character exists in current layout
        in_current = False
        if current_layout == Layout.QWERTY and key in KEYS_QWERTY:
            in_current = True
        elif current_layout == Layout.QWERTY_SHIFT and key in KEYS_QWERTY_SHIFT:
            in_current = True
        elif current_layout == Layout.NUMBERS_SYMBOLS and key in KEYS_NUMBERS_SYMBOL:
            in_current = True
        elif current_layout == Layout.SYMBOLS_SHIFT and key in KEYS_SYMBOLS_SHIFT:
            in_current = True

        if in_current:
            typed_password.append(key)
            # Special Case: Shift usually resets after one char (unless caps lock, assuming single press here)
            if current_layout == Layout.QWERTY_SHIFT:
                current_layout = Layout.QWERTY
            continue

        # 2. If not in current, determine target layout and switch
        target_layout = get_char_layout(key)

        if current_layout == Layout.QWERTY:
            if target_layout == Layout.QWERTY_SHIFT:
                typed_password.extend(["SHIFT", key])
                # Shift creates momentary latch, resets to Qwerty
                current_layout = Layout.QWERTY
            elif target_layout == Layout.NUMBERS_SYMBOLS:
                typed_password.extend(["?123", key])
                current_layout = Layout.NUMBERS_SYMBOLS
            elif target_layout == Layout.SYMBOLS_SHIFT:
                # Qwerty -> Numbers -> Shift -> Symbols
                typed_password.extend(["?123", "SHIFT", key])
                current_layout = Layout.SYMBOLS_SHIFT

        elif current_layout == Layout.NUMBERS_SYMBOLS:
            if target_layout == Layout.QWERTY:
                typed_password.extend(["?123", key])  # Hit ?123 to go back
                current_layout = Layout.QWERTY
            elif target_layout == Layout.QWERTY_SHIFT:
                typed_password.extend(["?123", "SHIFT", key])
                current_layout = Layout.QWERTY  # Shift resets
            elif target_layout == Layout.SYMBOLS_SHIFT:
                typed_password.extend(["SHIFT", key])
                current_layout = Layout.SYMBOLS_SHIFT

        elif current_layout == Layout.SYMBOLS_SHIFT:
            if target_layout == Layout.QWERTY:
                typed_password.extend(["?123", key])  # Often returns to ABC
                current_layout = Layout.QWERTY
            elif target_layout == Layout.QWERTY_SHIFT:
                typed_password.extend(["?123", "SHIFT", key])
                current_layout = Layout.QWERTY
            elif target_layout == Layout.NUMBERS_SYMBOLS:
                typed_password.extend(["SHIFT", key])  # Shift toggles back to Numbers
                current_layout = Layout.NUMBERS_SYMBOLS

    return typed_password


def initialize_keys_dictionary():
    """Return a zero-count dict over all keyboard keys for the current layout."""
    keyboard_dict = {ch: 0 for ch in ALL_KEYBOARD_KEYS}
    return keyboard_dict


class PasswordProbDistribution:
    """
    Accumulates key-press frequency counts for passwords of a fixed typed length.

    password_keys_dicts is a list of per-position frequency dicts (one per typed
    token). After corpus processing, each dict is normalized by password_counter
    to yield per-position probability distributions.
    """
    def __init__(self, pass_len: int):
        self.pass_len = pass_len
        self.password_counter = 0
        self.password_keys_dicts = [initialize_keys_dictionary() for _ in range(pass_len)]


def generate_aprior_probs(corpus_path, aprior_dir_path, aprior_name, keyboard_type):
    """
    Generate a-priori probability distributions from a plaintext password corpus.

    Reads the corpus line by line, converts each password to its typed key
    sequence, and accumulates per-position key frequencies into
    PasswordProbDistribution objects (one per observed typed-password length).
    After processing, frequencies are normalized to probabilities and the
    result is serialized to <aprior_dir_path>/<aprior_name>.

    Args:
        corpus_path: Path to a plaintext file with one password per line.
        aprior_dir_path: Directory to write the output .pkl file.
        aprior_name: Filename for the saved distribution (e.g. "aprior_probs.pkl").
        keyboard_type: Keyboard variant — "gboard", "apple", or "samsung".
    """
    initialize_keyboard_layouts(keyboard_type)
    os.makedirs(aprior_dir_path, exist_ok=True)
    aprior_probs = {}
    with open(corpus_path, 'r', encoding='latin-1') as file:
        line_idx = 1
        t0 = time.time()
        for line in file:
            password = line.rstrip('\n')#line.strip().split()[1] #line.rstrip('\n')
            typed_password = convert_password_to_typed_password(password)
            password_len = len(typed_password)
            if password_len not in aprior_probs:
                aprior_probs[password_len] = PasswordProbDistribution(password_len)
            for i, key in enumerate(typed_password):
                if key in ALL_KEYBOARD_KEYS:
                    aprior_probs[password_len].password_keys_dicts[i][key] += 1
            aprior_probs[password_len].password_counter += 1
            line_idx += 1
            if line_idx % 1000000 == 0:
                t1 = time.time()
                print(f"Processed {line_idx} lines took: {t1-t0:.4f} seconds")
                t0 = t1

    for password_len in aprior_probs:
        for i in range(password_len):
            for key in ALL_KEYBOARD_KEYS:
                aprior_probs[password_len].password_keys_dicts[i][key] /= aprior_probs[password_len].password_counter

    with open(f"{aprior_dir_path}/{aprior_name}", "wb") as f:
        pickle.dump(aprior_probs, f)


def load_aprior_probs_dist(aprior_path):
    """
    Load a pre-computed a-priori probability distribution from disk.

    Args:
        aprior_path: Path to a .pkl file produced by generate_aprior_probs().

    Returns:
        Dict {typed_password_length: PasswordProbDistribution}.
    """
    with open(aprior_path, "rb") as f:
        aprior_probs_dist = pickle.load(f)
    return aprior_probs_dist


def initialize_keyboard_layouts(keyboard_type):
    """
    Reinitialize all module-level keyboard layout globals for the given type.

    Must be called before any function that depends on ALL_KEYBOARD_KEYS,
    TOKEN_TO_IDX, or the layout objects (e.g. before generate_aprior_probs
    or when switching keyboard types at runtime).

    Args:
        keyboard_type: One of "gboard", "apple", or "samsung".

    Returns:
        (TOKEN_TO_IDX, NUM_TOKENS) for the selected keyboard type.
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

    global QWERTY_LAYOUT
    global QWERTY_SHIFT_LAYOUT
    global NUMBERS_SYMBOL_LAYOUT
    global SYMBOLS_SHIFT_LAYOUT
    global KEYS_QWERTY
    global KEYS_QWERTY_SHIFT
    global KEYS_NUMBERS_SYMBOL
    global KEYS_SYMBOLS_SHIFT
    global ALL_KEYBOARD_KEYS
    global ALL_TOKENS
    global TOKEN_TO_IDX
    global IDX_TO_TOKEN
    global NUM_TOKENS

    QWERTY_LAYOUT = QwertyKeyboardLayout(use_gboard, use_apple, use_samsung)
    QWERTY_SHIFT_LAYOUT = QwertyShiftKeyboardLayout(use_gboard, use_apple, use_samsung)
    NUMBERS_SYMBOL_LAYOUT = NumbersSymbolsKeyboardLayout(use_gboard, use_apple, use_samsung)
    SYMBOLS_SHIFT_LAYOUT = SymbolsShiftKeyboardLayout(use_gboard, use_apple, use_samsung)
    KEYS_QWERTY = set(QWERTY_LAYOUT.get_keys())
    KEYS_QWERTY_SHIFT = set(QWERTY_SHIFT_LAYOUT.get_keys())
    KEYS_NUMBERS_SYMBOL = set(NUMBERS_SYMBOL_LAYOUT.get_keys())
    KEYS_SYMBOLS_SHIFT = set(SYMBOLS_SHIFT_LAYOUT.get_keys())
    ALL_KEYBOARD_KEYS = (KEYS_QWERTY | KEYS_QWERTY_SHIFT | KEYS_NUMBERS_SYMBOL | KEYS_SYMBOLS_SHIFT)
    ALL_TOKENS = sorted(list(ALL_KEYBOARD_KEYS))
    TOKEN_TO_IDX = {token: i for i, token in enumerate(ALL_TOKENS)}
    IDX_TO_TOKEN = {i: token for token, i in TOKEN_TO_IDX.items()}
    NUM_TOKENS = len(ALL_TOKENS)

    return TOKEN_TO_IDX, NUM_TOKENS


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a-prior typed probability distribution")
    parser.add_argument("--corpus-path", type=str, default="", help="Path to the password corpus")
    parser.add_argument("--aprior-dir", type=str, default="../utils/a_prior_probs", help="Directory to save aprior probability distribution")
    parser.add_argument("--aprior-name", type=str, default="aprior_probs_data_weakpass_4.pkl",help="Name of the aprior probability distribution")
    parser.add_argument("--keyboard-type", type=str, default="gboard", choices=["gboard", "apple", "samsung"],help="Keyboard type")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    generate_aprior_probs(args.corpus_path, args.aprior_dir, args.aprior_name, args.keyboard_type)
