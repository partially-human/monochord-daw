"""System audio output for the native backend (PipeWire, ALSA, PulseAudio)."""

import shutil
import subprocess

# (executable, args to play a WAV file)
_FILE_PLAYERS = ["pw-play", "aplay", "paplay"]


def play_file(filepath: str) -> bool:
    """Plays a WAV file using the best available system player."""
    for player in _FILE_PLAYERS:
        if shutil.which(player):
            try:
                res = subprocess.run([player, filepath], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
            except OSError:
                continue
            if res.returncode == 0:
                return True
    return False

