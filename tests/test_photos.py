"""Every newspaper photo belongs to one story, and no picture trouble ever costs the page."""
import importlib.util
import os
import re
import unittest

_spec = importlib.util.spec_from_file_location(
    "tn_photos", os.path.join(os.path.dirname(os.path.dirname(__file__)), "TomorrowNews", "photos.py"))
photos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(photos)

FIG = '<figure class="x"><img {} alt="{}"><figcaption>Caption {}</figcaption></figure>'


def story(n, img, lead=False):
    return f'<article class="story{" lead" if lead else ""}"><h3>Headline number {n}</h3>{img}<p>Text {n}.</p></article>'


def ordered(n, **k):
    return story(n, FIG.format(f'data-photo="Snow over a village in country {n}"', f"alt {n}", n), **k)


class Photos(unittest.TestCase):
    def take(self, page, answer=lambda order: f"https://x.net/p/{abs(hash(order))}.png"):
        asked = []
        return photos.place_photos(page, lambda o: (asked.append(o), answer(o))[1], "test"), asked

    def test_each_story_gets_its_own(self):
        page, asked = self.take("".join(ordered(n) for n in range(3)))
        found = re.findall(r'<img src="([^"]+)" alt="alt (\d)">', page)
        self.assertEqual([n for _, n in found], ["0", "1", "2"])
        self.assertEqual(len({u for u, _ in found}), 3)
        self.assertEqual(len(asked), 3)
        self.assertNotIn("data-photo", page)

    def test_an_address_the_model_wrote_is_never_used(self):
        page, asked = self.take(story(1, FIG.format('src="https://made.up/a.png"', "A harbour at dawn in Chile", 1)))
        self.assertNotIn("made.up", page)
        self.assertEqual(asked, ["A harbour at dawn in Chile"])

    def test_the_same_order_twice_is_one_photo(self):
        page, asked = self.take(ordered(1) + ordered(1).replace("Headline number 1", "Other"))
        self.assertEqual((len(asked), page.count("<img"), page.count("<figcaption")), (1, 1, 1))

    def test_no_photo_means_no_figure_and_no_caption(self):
        def refuse(_):
            raise RuntimeError("down")
        for answer in (lambda o: None, refuse, lambda o: "IMAGE_UNAVAILABLE"):
            page, _ = self.take(ordered(1) + ordered(2), answer)
            self.assertEqual(page, story(1, "") + story(2, ""))

    def test_the_lead_comes_first_when_there_are_too_many(self):
        page, asked = self.take("".join(ordered(n) for n in range(5)) + ordered(9, lead=True))
        self.assertEqual(len(asked), photos.LIMIT)
        self.assertIn("alt 9", page)
        self.assertEqual(page.count("<figure"), photos.LIMIT)

    def test_a_page_without_orders_stays_as_it_is(self):
        self.assertEqual(self.take(story(1, ""))[0], story(1, ""))

    def test_no_twice(self):
        a, b = (FIG.format(f'src="https://x.net/media/{n}_w1200_q82.webp?v=1"', n, n) for n in "ab")
        same = a.replace("_w1200_q82.webp?v=1", ".png")                 # the same picture in another size
        self.assertEqual(photos.no_twice(story(1, a) + story(2, b) + story(3, same), "t"), story(1, a) + story(2, b) + story(3, ""))
        self.assertEqual(photos.no_twice(story(1, a) + story(2, b), "t"), story(1, a) + story(2, b))

    def test_cut_without_a_figure(self):
        page = '<div class="pic"><img src="a.png"><p class="caption">Words</p></div><p>Text</p>'
        self.assertEqual(photos.cut(page, *re.search("<img[^>]*>", page).span()), "<p>Text</p>")
        page = '<figure><img src="a.png"><img src="b.png"><figcaption>Both</figcaption></figure>'
        self.assertIn('<img src="b.png">', photos.cut(page, *re.search("<img[^>]*>", page).span()))


if __name__ == "__main__":
    unittest.main()
