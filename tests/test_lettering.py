"""The lettering prompt must tell the image model the order to read the balloons in."""
import unittest

from ComicBook.lettering import build_lettering_prompt, cast_block, off_picture, off_voices, one_line_per_speaker, reading_order_rule


class ReadingOrderTest(unittest.TestCase):
    panel = {"dialogue": "SAYO: Where is it?\nTOMOE: Up there!", "caption": "Dawn."}

    def test_lines_are_numbered_in_script_order(self):
        p = build_lettering_prompt(self.panel, "", "en")
        self.assertLess(p.index("1. A balloon for the character called SAYO"),
                        p.index("2. A balloon for the character called TOMOE"))
        self.assertIn("READING ORDER", p)

    def test_order_is_by_height_and_mirrors_for_persian(self):
        en, fa = reading_order_rule(2, "en"), reading_order_rule(2, "fa")
        for rule in (en, fa):
            self.assertIn("LOWER than the one before", rule)
            self.assertIn("Never move, add, copy or remove a person", rule)
        self.assertIn("then left to right", en)
        self.assertIn("then right to left", fa)
        self.assertIn("top right corner", build_lettering_prompt(self.panel, "", "fa"))
        self.assertIn("top left corner", build_lettering_prompt(self.panel, "", "en"))

    def test_single_line_needs_no_order_rule(self):
        p = build_lettering_prompt({"dialogue": "SAYO: Hi."}, "", "en")
        self.assertNotIn("READING ORDER", p)

    def test_an_exchange_on_one_line_becomes_one_balloon_each(self):
        raw = "RUE: A little water might help. ELIAN: I know. I'm checking. RUE: You can't negotiate with it."
        self.assertEqual(one_line_per_speaker(raw).split("\n"), [
            "RUE: A little water might help.", "ELIAN: I know. I'm checking.", "RUE: You can't negotiate with it."])
        self.assertIn("3. A balloon for the character called RUE", build_lettering_prompt({"dialogue": raw}, "", "en"))
        self.assertEqual(one_line_per_speaker("سایو: کجاست؟ تومه: بالا!\nتومه: ببین"),
                         "سایو: کجاست؟\nتومه: بالا!\nتومه: ببین")

    def test_ordinary_colons_are_left_alone(self):
        for line in ("MAYA: Remember one thing: never pull.", "QIN: One rule. The time: 10:30.", "No speaker here.",
                     "CHIAMANTE 1: Regola di MODEM-MA\u2019AM: un solo bip d\u2019addio. Due bip?"):
            self.assertEqual(one_line_per_speaker(line), line)

    def test_every_way_the_cast_was_ever_written(self):
        names = lambda text: [line[2:].split(":")[0] for line in cast_block(text).split("\n")]  # noqa: E731
        self.assertEqual(names("ADA BELL \u2014 calm. Visual: black braid. VESPER QUILL \u2014 loud. Visual: red coat."),
                         ["ADA BELL", "VESPER QUILL"])
        self.assertEqual(names("Elian Voss \u2014 precise. Visual: silver hair. Wears: a coat. Rue Bell \u2014 dry. Visual: curls."),
                         ["Elian Voss", "Rue Bell"])
        self.assertEqual(names("Sayo: 16, wiry, a red coat. Aunt Tomoe: 50, grey bun."), ["Sayo", "Aunt Tomoe"])
        self.assertEqual(names("General Qin (the old guard): proud. Visual: a helmet.\n\nMa Dahu (a dancer): round."),
                         ["General Qin", "Ma Dahu"])
        self.assertEqual(names("Marta Varga (38), the eldest: tall. Ivo Varga (31), her brother: short."),
                         ["Marta Varga", "Ivo Varga"])
        self.assertTrue(cast_block("Rue Bell: dark curls. Wears a green jacket.").startswith("- Rue Bell: wears a green jacket. dark"))
        self.assertIn("a tall man in red", cast_block("there is a tall man in red"))

    def test_a_voice_from_elsewhere_has_its_own_balloon(self):
        for label, want in {"CALLER 1 (BBS post)": ("CALLER 1", "screen"), "MINA (note)": ("MINA", "writing"), "LEDA (draft)": ("LEDA", "writing"),
                            "MINA (on the phone)": ("MINA", "phone"), "MINA (off-screen)": ("MINA", "off"), "MINA (sullo schermo)": ("MINA", "screen"),
                            "MINA (fuori campo)": ("MINA", "off"), "مینا (روی صفحه)": ("مینا", "screen"), "مینا (پشت تلفن)": ("مینا", "phone"),
                            "مینا (بیرون کادر)": ("مینا", "off"), "مینا (نوشته)": ("مینا", "writing"), "MINA (per iscritto)": ("MINA", "writing"),
                            "MINA (whispering)": ("MINA", ""), "MINA (reading the letter)": ("MINA", ""), "MINA": ("MINA", "")}.items():
            self.assertEqual(off_picture(label), want, label)
        raw = "CALLER 1 (BBS post): Is she real? MINA (on the phone): No! LEDA: I am."
        self.assertEqual(one_line_per_speaker(raw).count("\n"), 2)
        cast = "- MINA ALVAREZ: two long black braids, denim overalls\n- LEDA QUIRK: a black bob, a teal hoodie"
        p = build_lettering_prompt({"dialogue": raw}, cast, "en")
        self.assertIn("SQUARE corners", p)
        self.assertIn("JAGGED", p)
        self.assertNotIn("called MINA", p)
        self.assertIn("called LEDA", p)
        self.assertNotIn("BBS post", p)
        self.assertEqual(off_voices(raw, "it"), [{"speaker": "CALLER 1", "mark": "(sullo schermo)"}, {"speaker": "MINA", "mark": "(al telefono)"}])
        self.assertEqual(off_voices("LEDA: Hi."), [])

    def test_the_look_stands_next_to_the_line(self):
        cast = '- RUE BELL: dark curls in a high bun, green jacket\n- ELIAN VOSS: tall, white hair, long cream coat'
        p = build_lettering_prompt({"dialogue": "ELIAN: One."}, cast, "en")
        self.assertIn("called ELIAN (tall, white hair, long cream", p)


if __name__ == "__main__":
    unittest.main()
