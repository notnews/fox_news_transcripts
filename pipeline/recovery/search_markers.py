"""Remove legacy inline Fox search links without deleting spoken 'search'."""

import re

MARKER = re.compile(r"[ \n]?\( *search *\)")


def strip_markers(text):
    """Keep a word separator when a marker directly precedes another word."""

    def replace(match):
        following = text[match.end() : match.end() + 1]
        if following.isalnum():
            # One archived link splits the newspaper name mid-word.
            if text[: match.start()].endswith("The Global & Mai") and following == "l":
                return ""
            return " "
        return ""

    return MARKER.subn(replace, text) if "search" in text else (text, 0)
