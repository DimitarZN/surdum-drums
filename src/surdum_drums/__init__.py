"""Physically modelled tapan, tarabuka (darabuka) and dajre for players who cannot hear.

    import surdum_drums as sd
    score = {"seed": 1, "strokes": [{"t": 0.05, "inst": "tapan", "stroke": "kukuda", "v": 7.5}]}
    if __name__ == "__main__":             # needed with jobs other than 1: the worker processes import this script
        out = sd.render(score)             # dict(mix=[2, n] float64 at 48 kHz, stems=..., info=...)
        sd.write(out, "hit.wav")
        print(sd.describe_audio(out["mix"]))   # what it played, in numbers

See AGENTS.md for the vocabulary, the idioms and how to check your own work by measurement.
"""
__version__ = "0.1.0"

from .score import validate, vocabulary, ScoreError, load  # noqa: E402,F401
from .renderer import render, write, mix_stems, FS  # noqa: E402,F401
from .describe import describe_audio, describe_score, describe_file, describe_stems, report  # noqa: E402,F401
