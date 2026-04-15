"""
Text preprocessing utilities for the language identification pipeline.
"""
import re
import string


def clean_text(text: str) -> str:
    """
    Clean and normalise input text for language detection.

    Steps:
        1. Convert to lowercase
        2. Remove URLs
        3. Remove digits
        4. Remove standard ASCII punctuation (preserve Unicode scripts)
        5. Collapse multiple spaces / strip
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Remove ASCII punctuation only (keep non-Latin characters intact)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
