"""SafePlate - offline spoken reminders.

Graft from Arif's LabelGuard (his speak.py, in this repo's history at tag solo-builds-2026-12-05): the Windows built-in System.Speech
synthesiser through PowerShell, cached by text. Nothing is downloaded, nothing leaves the laptop.
SafePlate adds say(): plays in a background thread and never blocks the live loop; if a sentence
is already being spoken, the new one is skipped (no queue of stale reminders).
On macOS the built-in `say` command is used (offline). On any other system say() does nothing: check available().
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import threading

_DIR = os.path.join(tempfile.gettempdir(), "safeplate_tts")
_TIMEOUT_S = 20
_busy = threading.Lock()


def available() -> bool:
    """True where a built-in offline voice exists (Windows System.Speech, macOS `say`)."""
    return sys.platform in ("win32", "darwin")


def speak_to_wav(text: str) -> str | None:
    """Write `text` as speech to a .wav file and return its path. None on failure; never raises. (Arif)"""
    try:
        text = " ".join(str(text or "").split())
        if not text or sys.platform != "win32":
            return None
        os.makedirs(_DIR, exist_ok=True)
        path = os.path.join(_DIR, hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] + ".wav")
        if os.path.isfile(path) and os.path.getsize(path) > 44:
            return path                      # same sentence as before: reuse, no synthesis
        safe_text = text.replace("'", "''")
        safe_path = path.replace("'", "''")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{safe_path}'); "
            f"$s.Speak('{safe_text}'); "
            "$s.Dispose()"
        )
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, timeout=_TIMEOUT_S, creationflags=flags)
        if done.returncode == 0 and os.path.isfile(path) and os.path.getsize(path) > 44:
            return path
        try:
            if os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass
        return None
    except Exception:
        return None


def _play(text: str, play: bool) -> None:
    try:
        if sys.platform == "darwin":
            text = " ".join(str(text or "").split())
            if text and play:
                subprocess.run(["say", "--", text], timeout=_TIMEOUT_S, capture_output=True)   # list argv: no shell
            return
        path = speak_to_wav(text)
        if path and play:
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME)
    except Exception:
        pass
    finally:
        _busy.release()


def say(text: str, play: bool = True) -> bool:
    """Speak in the background. Returns False (and does nothing) if something is already being spoken."""
    if not text or not _busy.acquire(blocking=False):
        return False
    threading.Thread(target=_play, args=(text, play), daemon=True).start()
    return True


def warm(texts) -> None:
    """Make the wav files for the usual reminders ahead of time, in the background, silently."""
    threading.Thread(target=lambda: [speak_to_wav(t) for t in texts], daemon=True).start()


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    p = speak_to_wav(" ".join(sys.argv[1:]) or "Slow down. Chew and swallow first.")
    print(p, f"{time.perf_counter() - t0:.2f} s")
