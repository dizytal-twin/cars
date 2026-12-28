"""Makes the warner:   uv run --no-project --python 3.13 python cars/dizytal/dump/make/beep.py     (needs ffmpeg; then npm run sounds -- cars/dizytal/dump measures it)
A tone of 1250 Hz with a little of its third harmonic, as a small horn has it. Half a second holds a whole number of turns, so that it goes round without a seam; the beat is not in here but in the joint `beep`, which the lamps follow too."""
import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
RATE, HZ, SECONDS = 48000, 1250, .5
out = Path(__file__).resolve().parents[1] / 'sounds/beep.ogg'; out.parent.mkdir(exist_ok=True)
turn = [2 * math.pi * HZ * i / RATE for i in range(int(RATE * SECONDS))]; samples = b''.join(int(32767 * .5 * (math.sin(t) + .22 * math.sin(3 * t) + .06 * math.sin(5 * t))).to_bytes(2, 'little', signed=True) for t in turn)
with tempfile.TemporaryDirectory() as d:
    with wave.open(str(Path(d) / 'beep.wav'), 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(samples)
    sys.exit(subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(Path(d) / 'beep.wav'), '-c:a', 'libopus', '-b:a', '64k', '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:a', '+bitexact', str(out)]).returncode)
