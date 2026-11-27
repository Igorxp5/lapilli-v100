"""The chat page's header carries Load / Unload: one button posting POST /load and POST /unload.

Pins, as text: the button sits in the header between the status pill and the theme button; the click asks before
unloading and never during a reply; the POST's state is painted at once and held until a poll that started after it
agrees; a 409 says the model is busy; the CSS keeps the row still when the label changes and frees the width on a
narrow screen.
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "serve" / "web"


class WebLoadUnload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (WEB / "lapilli.html").read_text(encoding="utf-8")
        cls.js = (WEB / "lapilli.js").read_text(encoding="utf-8")
        cls.css = (WEB / "lapilli.css").read_text(encoding="utf-8")

    def test_header_button_between_pill_and_theme(self):
        self.assertIn('id="btn-modele"', self.html)
        self.assertLess(self.html.index('id="pastille"'), self.html.index('id="btn-modele"'))
        self.assertLess(self.html.index('id="btn-modele"'), self.html.index('id="btn-theme"'))
        self.assertIn('id="btn-modele" type="button" title="Waiting for the server" disabled', self.html)

    def test_button_posts_load_and_unload(self):
        self.assertIn('$("btn-modele").onclick', self.js)
        self.assertIn('fetch(chargement ? "load" : "unload", {method: "POST", headers: entetes(true), body: "{}"})',
                      self.js)

    def test_unload_asks_first_and_never_interrupts_a_reply(self):
        self.assertIn('confirm("Unload the model and free the GPU?', self.js)
        self.assertIn('if (!chargement && !confirm(', self.js)          # only the unload path asks
        self.assertIn("function pageOccupee(live)", self.js)
        for busy in ('etat === "reading"', 'etat === "generating"', 'etat === "loading"', 'live.queued'):
            self.assertIn(busy, self.js)
        self.assertIn("!!enCours", self.js)

    def test_the_post_is_held_until_a_newer_poll_agrees(self):
        self.assertIn("tenueModele = {etat, apres: releveNumero};", self.js)
        self.assertIn("const numero = ++releveNumero;", self.js)
        self.assertIn("if (numero > tenueModele.apres) tenueModele = null;", self.js)

    def test_the_server_statuses_are_each_handled(self):
        for status in ('statut === "loaded"', 'statut === "unloaded"', 'statut === "not loaded"',
                       'statut === "busy"', 'statut === "unsupported"'):
            self.assertIn(status, self.js)
        self.assertIn("Stop the reply, then unload.", self.js)
        self.assertIn('r.status === 401 ? "This server requires an API key: add it under About."', self.js)

    def test_the_header_row_keeps_its_width(self):
        self.assertIn("#btn-modele { flex: none; min-width: 7.75rem; }", self.css)
        self.assertIn("@media (max-width: 860px) { #btn-modele { min-width: 0; } }", self.css)
        self.assertIn("@media (max-width: 560px) { #btn-modele { padding: 0 10px; } }", self.css)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebLoadUnloadParses(unittest.TestCase):
    def test_lapilli_js_parses(self):
        r = subprocess.run(["node", "--check", str(WEB / "lapilli.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
