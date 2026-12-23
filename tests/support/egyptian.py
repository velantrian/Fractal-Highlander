"""A visible Egyptian hieroglyph next to the invisible Egyptian blanks.

U+13443 (lost sign) entered Unicode after the 13.0 tables that Python
3.10 ships. There it is an unassigned code point, and the memory layers
refuse unassigned code points on purpose, so the honest neighbour on 3.10
is the last hieroglyph its tables know.
"""
import unicodedata

LOST_SIGN = ("\U00013443" if unicodedata.category("\U00013443") != "Cn"
             else "\U0001342e")
LOST_SIGN_CORNER = ("\U00013446" if unicodedata.category("\U00013446") != "Cn"
                    else "\U0001342d")
