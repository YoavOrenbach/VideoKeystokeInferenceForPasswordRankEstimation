"""
keyboard_layout.py
------------------
Defines normalized keyboard layouts for Gboard, Apple, and Samsung keyboards.

Each layout stores key labels, their centers, and their sizes in a coordinate
system where the full keyboard width is 1.0. The aspect_ratio field defines
the keyboard height relative to width. These layouts are used by the video
probability module to map finger touch positions to key probability distributions.
"""

from abc import ABC, abstractmethod
import enum


class Layout(enum.Enum):
    """Enum representing the four possible keyboard layout states."""
    QWERTY = 1
    QWERTY_SHIFT = 2
    NUMBERS_SYMBOLS = 3
    SYMBOLS_SHIFT = 4


class KeyboardLayout(ABC):
    """
    Abstract base class for a normalized keyboard layout.

    Subclasses define the concrete key arrangement by calling _add_row()
    inside define_layout(). All coordinates are normalized: width spans
    [0, 1] and height is determined by aspect_ratio.
    """
    def __init__(self, use_gboard=True, use_apple=False, use_samsung=False):
        self.layout_type = None
        self.keys = []
        self.key_centers = []
        self.key_sizes = []
        self.row_y_positions = []  # Index of row for each key
        self.key_counts = {}
        self.aspect_ratio = 0.4  # Default, can be overridden
        self.kw = 0.095
        self.kh = 0.09
        self.use_gboard = use_gboard
        self.use_apple = use_apple
        self.use_samsung = use_samsung
        self.define_layout()

    @abstractmethod
    def define_layout(self):
        pass

    def get_keys(self):
        """Return the ordered list of key labels in this layout."""
        return self.keys

    def get_type(self):
        """Return the Layout enum value for this layout."""
        return self.layout_type

    def _add_row(self, keys, row_idx, start_y, start_x, key_width, key_height, row_spacing, special_widths=None):
        """Helper to add a row of keys."""
        if special_widths is None:
            special_widths = {}

        current_x = start_x
        row_y_center = start_y + key_height / 2

        for key in keys:
            # Determine width
            w = special_widths.get(key, key_width)

            self.keys.append(key)
            self.key_centers.append((current_x + w / 2, row_y_center))
            self.key_sizes.append((w, key_height))
            self.row_y_positions.append(row_idx)

            if key not in self.key_counts:
                self.key_counts[key] = 1
            else:
                self.key_counts[key] += 1

            current_x += w

# ==========================================
# GBOARD APPLE SAMSUNG LAYOUTS
# ==========================================

class QwertyKeyboardLayout(KeyboardLayout):
    """Standard QWERTY layout (lowercase letters + space + punctuation row)."""
    def define_layout(self):
        self.layout_type = Layout.QWERTY
        self.aspect_ratio = 0.4
        kw, kh = 0.095, 0.09
        spacing = 0.1

        i = 0
        if self.use_samsung:
            self._add_row(list("1234567890"), 0, 0.05 + (spacing * i), 0.025, kw, kh, spacing)
            i += 1

        # Row 1
        self._add_row(list("qwertyuiop"), 0, 0.05 + (spacing * i), 0.025, kw, kh, spacing)
        i += 1
        # Row 2
        self._add_row(list("asdfghjkl"), 1, 0.05 + (spacing * i), 0.0725, kw, kh, spacing)
        i += 1
        # Row 3
        self._add_row(['SHIFT'] + list("zxcvbnm") + ['⌫'], 2, 0.05 + (spacing * i), 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})
        i += 1
        # Row 4
        if self.use_gboard or self.use_samsung:
            self._add_row(['?123', ',', ' ', '.', '↵'], 3, 0.05 + (spacing * i), 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})

        if self.use_apple:
            # Apple (no comma, period):
            self._add_row(['?123', ' ', '↵'], 3, 0.05 + (spacing * i), 0.025, kw, kh, spacing, special_widths={'123': kw * 2.5, ' ': kw * 5, '↵': kw * 2.5})


class QwertyShiftKeyboardLayout(KeyboardLayout):
    """QWERTY layout with Shift active (uppercase letters)."""
    def define_layout(self):
        self.layout_type = Layout.QWERTY_SHIFT
        self.aspect_ratio = 0.4
        kw, kh = 0.095, 0.09
        spacing = 0.1

        i = 0
        if self.use_samsung:
            self._add_row(list("1234567890"), 0, 0.05 + (spacing * i), 0.025, kw, kh, spacing)
            i += 1

        self._add_row(list("QWERTYUIOP"), 0, 0.05 + (spacing * i), 0.025, kw, kh, spacing)
        i += 1
        self._add_row(list("ASDFGHJKL"), 1, 0.05 + (spacing * i), 0.0725, kw, kh, spacing)
        i += 1
        self._add_row(['SHIFT'] + list("ZXCVBNM") + ['⌫'], 2, 0.05 + (spacing * i), 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})
        i += 1
        if self.use_gboard or self.use_samsung:
            self._add_row(['?123', ',', ' ', '.', '↵'], 3, 0.05 + (spacing * i), 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})

        if self.use_apple:
            # Apple (no comma, period):
            self._add_row(['?123', ' ', '↵'], 3, 0.05 + (spacing * i), 0.025, kw, kh, spacing,special_widths={'123': kw * 2.5, ' ': kw * 5, '↵': kw * 2.5})


class NumbersSymbolsKeyboardLayout(KeyboardLayout):
    """Numbers and primary symbols layout (?123 page)."""
    def define_layout(self):
        self.layout_type = Layout.NUMBERS_SYMBOLS
        self.aspect_ratio = 0.4
        kw, kh = 0.095, 0.09
        spacing = 0.1

        self._add_row(list("1234567890"), 0, 0.05, 0.025, kw, kh, spacing)
        # Gboard
        if self.use_gboard:
            self._add_row(['@', '#', '$', '_', '&', '-', '+', '(', ')', '/'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '*', '"', "'", ':', ';', '!', '?', '⌫'], 2, 0.05 + spacing * 2, 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})  # Shift here maps to Symbols page 2
            self._add_row(['?123', ',', ' ', '.', '↵'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})

        # Apple:
        if self.use_apple:
            self._add_row(['-', '/', ':', ';', '(', ')', '$', '&', '@', '"'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '.', ',', '?', '!', "'", '⌫'], 2, 0.05 + spacing * 2, 0.025, kw*1.4, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})
            self._add_row(['?123', ' ', '↵'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing, special_widths={'?123': kw * 2.5, ' ': kw * 5, '↵': kw * 2.5})

        # Samsung
        if self.use_samsung:
            self._add_row(['+', '×', '÷', '=', '/', '_', '<', '>', '[', ']'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['!', '@', '#', '$', '%', '^', '&', '*', '(', ')'], 2, 0.05 + spacing * 2, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '-', "'", '"', ':', ';', ',', '?', '⌫'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})  # Shift here maps to Symbols page 2
            self._add_row(['?123', ',', ' ', '.', '↵'], 4, 0.05 + spacing * 4, 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})


class SymbolsShiftKeyboardLayout(KeyboardLayout):
    """Secondary symbols layout (Shift page of ?123, e.g. ~`|•√π...)."""
    def define_layout(self):
        self.layout_type = Layout.SYMBOLS_SHIFT
        self.aspect_ratio = 0.4
        kw, kh = 0.095, 0.09
        spacing = 0.1

        # Gboard
        if self.use_gboard:
            self._add_row(['~', '`', '|', '•', '√', 'π', '÷', '×', '§', '∆'], 0, 0.05, 0.025, kw, kh, spacing)
            self._add_row(['£', '₵', '€', '¥', '^', '°', '=', '{', '}', '\\'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '%', '©', '®', '™', '✓', '[', ']', '⌫'], 2, 0.05 + spacing * 2, 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})
            self._add_row(['?123', '<', ' ', '>', '↵'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})

        # Apple:
        if self.use_apple:
            self._add_row(['[', ']', '{', '}', '#', '%', '^', '*', '+', '='], 0, 0.05, 0.025, kw, kh, spacing)
            self._add_row(['_', '\\', '|', '~', '<', '>', '€', '£', '¥', '•'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '.', ',', '?', '!', "'", '⌫'], 2, 0.05 + spacing * 2, 0.025, kw * 1.4, kh, spacing,special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})
            self._add_row(['?123', ' ', '↵'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing,special_widths={'?123': kw * 2.5, ' ': kw * 5, '↵': kw * 2.5})

            # Samsung
        if self.use_samsung:
            self._add_row(list("1234567890"), 0, 0.05, 0.025, kw, kh, spacing)
            self._add_row(['`', '~', '\\', '|', '{', '}', '€', '£', '¥', '$'], 1, 0.05 + spacing, 0.025, kw, kh, spacing)
            self._add_row(['°', '•', '〇', '⬤', '□', '⏹', '♤', '♡', '♢', '♧'], 2, 0.05 + spacing * 2, 0.025, kw, kh, spacing)
            self._add_row(['SHIFT', '☆', '▪', 'Ω', '《', '》', '↓', '¿', '⌫'], 3, 0.05 + spacing * 3, 0.025, kw, kh, spacing, special_widths={'SHIFT': kw * 1.5, '⌫': kw * 1.5})  # Shift here maps to Symbols page 2
            self._add_row(['?123', ',', ' ', '.', '↵'], 4, 0.05 + spacing * 4, 0.025, kw, kh, spacing, special_widths={'?123': kw * 1.5, ' ': kw * 5, '↵': kw * 1.5})
