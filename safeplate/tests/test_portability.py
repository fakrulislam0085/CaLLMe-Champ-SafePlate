"""Guards that keep the repo working on Windows as well as macOS/Linux. Static, so they run (and fail) on any OS.

Windows opens text files with the legacy code page (cp1252) unless told otherwise, which breaks on characters such as
curly quotes and dashes that this project writes and reads. These tests fail the build if one slips back in."""
import ast
import os
import unittest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SKIP_DIRS = {".venv", "venv", "builds", "__pycache__", ".git", "models", "node_modules"}


def _py_files():
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _kw(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _is_binary_mode(call):
    mode = call.args[1] if len(call.args) > 1 else _kw(call, "mode")
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value


class TestPortability(unittest.TestCase):
    def test_text_files_always_name_their_encoding(self):
        bad = []
        for path in _py_files():
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), path)
            for n in ast.walk(tree):
                if not isinstance(n, ast.Call):
                    continue
                f = n.func
                is_open = isinstance(f, ast.Name) and f.id == "open"
                is_path_text = isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text")
                if not (is_open or is_path_text):
                    continue
                if is_open and _is_binary_mode(n):
                    continue
                enc_pos = (2 if is_open else (0 if f.attr == "read_text" else 1))
                if _kw(n, "encoding") is None and len(n.args) <= enc_pos:
                    bad.append(f"{os.path.relpath(path, ROOT)}:{n.lineno}")
        self.assertEqual(bad, [], "text-mode file access without encoding= (breaks on Windows): " + ", ".join(bad))

    def test_no_hardcoded_unix_temp_or_home_paths(self):
        bad = []
        for path in _py_files():
            if os.path.basename(path) == "test_portability.py":
                continue
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), path)
            for n in ast.walk(tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and (
                        n.value.startswith(("/tmp", "/Users/", "/home/", "/var/")) and "\n" not in n.value):
                    bad.append(f"{os.path.relpath(path, ROOT)}:{n.lineno}")
        self.assertEqual(bad, [], "hard-coded Unix path (use tempfile / pathlib): " + ", ".join(bad))

    def test_weight_search_uses_real_paths_not_string_concatenation(self):
        from safeplate import config
        for d in config.weight_dirs():
            self.assertTrue(os.path.isabs(os.fspath(d)) or str(d).startswith(("models", "prep")), d)
