import sys
import unittest
from unittest import mock

import speak


class TestSpeakPlatforms(unittest.TestCase):
    def test_available_only_where_an_offline_voice_exists(self):
        for plat, want in (("win32", True), ("darwin", True), ("linux", False)):
            with mock.patch.object(sys, "platform", plat):
                self.assertEqual(speak.available(), want, plat)

    def test_macos_uses_say_with_a_list_argv_and_no_shell(self):
        speak._busy.acquire()                      # _play releases it, as say() would have taken it
        with mock.patch.object(sys, "platform", "darwin"), mock.patch.object(speak.subprocess, "run") as run:
            speak._play("Shorter than your care plan's interval.", True)
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["say", "--", "Shorter than your care plan's interval."])
        self.assertNotIn("shell", kwargs)
        self.assertTrue(speak._busy.acquire(blocking=False))   # the lock was released
        speak._busy.release()

    def test_other_systems_never_call_a_speech_command(self):
        speak._busy.acquire()
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(speak.subprocess, "run") as run:
            speak._play("hello", True)
        run.assert_not_called()
        speak._busy.acquire(blocking=False) and speak._busy.release()

    def test_say_refuses_empty_text_and_never_raises(self):
        self.assertFalse(speak.say(""))
