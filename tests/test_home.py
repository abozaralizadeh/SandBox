"""The home page's parts (home.py): three days, a missed run, runs that overlap."""
import json
import threading
import unittest
from datetime import date, timedelta
from unittest import mock

import home
import sitepub
from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError
from jobs import needed as planner


class FakeBlobs:
    """A container with Azure's rules for conditional writes. `before_write` lets a test slip
    another run in between a read and a write."""

    def __init__(self):
        self.data, self.version, self.lock, self.before_write = {}, 0, threading.Lock(), None

    def get_blob_client(self, name):
        box = self

        class Client:
            def download_blob(self):
                if name not in box.data:
                    raise ResourceNotFoundError()
                body, etag = box.data[name]
                return mock.Mock(readall=lambda: body, properties=mock.Mock(etag=etag))

            def upload_blob(self, data, overwrite=False, etag=None, match_condition=None, content_settings=None):
                hook, box.before_write = box.before_write, None
                if hook:
                    hook()
                with box.lock:
                    have = box.data.get(name)
                    if have and not overwrite:
                        raise ResourceExistsError()
                    if etag and (not have or have[1] != etag):
                        raise ResourceModifiedError()
                    box.version += 1
                    box.data[name] = (bytes(data), f"v{box.version}")

        return Client()

    def download_blob(self, name):
        return self.get_blob_client(name).download_blob()


def sink():
    s = sitepub.Sink.__new__(sitepub.Sink)
    s.out_dir, s.written, s.container = None, 0, FakeBlobs()
    return s


def write(s, name, obj):
    s.container.data[name] = ((obj if isinstance(obj, str) else json.dumps(obj)).encode(), f"x{name}{len(str(obj))}")


def part(s, app):
    return json.loads(s.read(f"home/{app}.json"))


PAGE = """<h1>Tomorrow News</h1>
<article><h2>Cuba asks for a debate {d}</h2><p>{long}</p></article>
<article><h2>Snow closes Welsh roads {d}</h2><figure><img alt="" src="https://x.blob.core.windows.net/tomorrownewsphotos/{d}_abc.png">
<figcaption>A bus</figcaption></figure><p>{long}</p></article>"""


def news_day(s, day, days):
    flat = day.replace("-", "")
    write(s, f"tomorrownews/{flat}_00_en.html", PAGE.format(d=flat, long="Many words about it. " * 5))
    write(s, "tomorrownews/index.json", {"editions": {"en": [f"{d}T00:00:00" for d in days]}, "latest": {"en": f"{day}T00:00:00"}})


def blog_day(s, days):
    write(s, "aiblog/pages.json", {d.replace("-", ""): {"title": f"Paper of {d}", "description": "About it.",
          "image": f"https://x.blob.core.windows.net/aiblogphotos/{d.replace('-', '')}_z.png"} for d in days})


class HomeParts(unittest.TestCase):
    def test_three_days_with_one_missed_run(self):
        s, days = sink(), []
        for n, day in enumerate(["2026-12-30", "2026-12-31", "2027-01-01"]):
            days.append(day)
            news_day(s, day, days)
            home.publish_home_part(s, "tomorrownews")
            # The blog's run of December 31 never happens.
            if day != "2026-12-31":
                blog_day(s, [d for d in days if d != "2026-12-31"])
                home.publish_home_part(s, "aiblog")
            self.assertEqual(part(s, "tomorrownews")["date"], day)
            self.assertEqual(part(s, "aiblog")["date"], ["2026-12-30", "2026-12-30", "2027-01-01"][n])
        self.assertEqual(part(s, "tomorrownews")["days"][-3:], "111")
        self.assertEqual(part(s, "aiblog")["days"][-3:], "101")
        self.assertEqual(len(part(s, "aiblog")["days"]), 755)

    def test_headline_and_picture_are_from_one_story(self):
        s = sink()
        news_day(s, "2026-12-31", ["2026-12-31"])
        card = home.publish_home_part(s, "tomorrownews")["card"]
        self.assertTrue(card["title"].startswith("Snow closes Welsh roads"))
        self.assertEqual(card["image"], "/media/tomorrownewsphotos/20261231_abc_w1200_q82.webp")
        self.assertTrue(card["more"][0].startswith("Cuba"))

    def test_a_broken_run_keeps_the_last_good_part(self):
        s = sink()
        news_day(s, "2026-12-31", ["2026-12-31"])
        home.publish_home_part(s, "tomorrownews")
        news_day(s, "2027-01-01", ["2026-12-31", "2027-01-01"])
        write(s, "tomorrownews/20270101_00_en.html", "<p>half a pa")
        with self.assertRaises(ValueError):
            home.publish_home_part(s, "tomorrownews")
        self.assertEqual(part(s, "tomorrownews")["date"], "2026-12-31")

    def test_publish_reports_the_failure_but_does_not_stop(self):
        s = sink()
        with mock.patch.object(sitepub, "Sink", return_value=s), \
                mock.patch.dict(sitepub.PUBLISHERS, {"aiblog": lambda *a, **k: None, "genbox": lambda *a, **k: None}), \
                mock.patch.object(sitepub, "make_thumbs"), mock.patch.object(sitepub, "make_home_pictures"):
            blog_day(s, ["2027-01-01"])            # GenBox has nothing readable, the blog is fine
            self.assertFalse(sitepub.publish(["genbox", "aiblog"]))
        self.assertEqual(part(s, "aiblog")["date"], "2027-01-01")

    def test_two_runs_of_different_apps_never_touch_each_other(self):
        s, days = sink(), ["2026-12-31", "2027-01-01"]
        news_day(s, days[1], days)
        blog_day(s, days)
        # The blog's run writes its part exactly between the newspaper's read and write.
        s.container.before_write = lambda: home.publish_home_part(s, "aiblog")
        home.publish_home_part(s, "tomorrownews")
        self.assertEqual([part(s, a)["date"] for a in ("tomorrownews", "aiblog")], ["2027-01-01"] * 2)

    def test_an_overtaken_run_of_the_same_app_does_not_roll_back(self):
        s = sink()
        news_day(s, "2026-12-31", ["2026-12-31"])
        home.publish_home_part(s, "tomorrownews")

        def faster():
            news_day(s, "2027-01-01", ["2026-12-31", "2027-01-01"])
            home.publish_home_part(s, "tomorrownews")
        # Built from December 31, overtaken by the January 1 run just before it writes.
        s.container.before_write = faster
        self.assertIsNone(home.publish_home_part(s, "tomorrownews"))
        self.assertEqual(part(s, "tomorrownews")["date"], "2027-01-01")
        self.assertEqual(len(part(s, "tomorrownews")["days"]), 755)

    def test_the_first_ever_write_can_be_overtaken_too(self):
        s = sink()
        blog_day(s, ["2026-12-31"])

        def faster():
            blog_day(s, ["2026-12-31", "2027-01-01"])
            home.publish_home_part(s, "aiblog")
        s.container.before_write = faster
        self.assertIsNone(home.publish_home_part(s, "aiblog"))
        self.assertEqual(part(s, "aiblog")["date"], "2027-01-01")

    def test_a_broken_file_is_replaced(self):
        s = sink()
        write(s, "home/aiblog.json", '{"date": "2099')
        blog_day(s, ["2027-01-01"])
        home.publish_home_part(s, "aiblog")
        self.assertEqual(part(s, "aiblog")["date"], "2027-01-01")

    def test_finds_of_the_newspaper_are_read_once(self):
        first = date(2025, 1, 25)
        days = [(first + timedelta(i)).isoformat() for i in range(60)]
        s = sink()
        for d in days:
            news_day(s, d, days)
        got = home.publish_home_part(s, "tomorrownews")["finds"]
        self.assertEqual([f["d"] for f in got], [days[8], days[56]])
        self.assertTrue(got[0]["i"].endswith("_w420_q72.webp"))
        del s.container.data[f"tomorrownews/{days[8].replace('-', '')}_00_en.html"]
        self.assertEqual(home.publish_home_part(s, "tomorrownews")["finds"], got)


class SmallPictures(unittest.TestCase):
    """The comic strip and the small news photo of the home page are made by the daily run."""

    def service(self, files):
        from io import BytesIO
        from PIL import Image
        box = FakeBlobs()
        for n, name in enumerate(files):
            buf = BytesIO()
            Image.new("RGB", (800, 533), (40 * n % 255, 90, 120)).save(buf, "PNG")
            box.data[name] = (buf.getvalue(), name)
        real = box.get_blob_client

        def client(name):
            c = real(name)
            c.exists = lambda: name in box.data
            return c
        box.get_blob_client = client
        return box, mock.patch.object(sitepub.BlobServiceClient, "from_connection_string",
                                      return_value=mock.Mock(get_container_client=lambda _n: box))

    def test_strip_of_an_episode(self):
        from io import BytesIO
        from PIL import Image
        stems = [f"20270101_0100_p{i}" for i in range(8)]
        page = "".join(f'<img src="/cbimg?u=x" data-full="https://x.blob.core.windows.net/comicbook-html/{s}.png">' for s in stems)
        self.assertEqual([home.panels(page)[0], home.panels(page)[-1], len(home.panels(page))], [stems[0], stems[7], 6])
        self.assertEqual(home.panels(page.split("p3")[0]), [])
        box, patch = self.service([f"{s}.png" for s in stems])
        card = {}
        with patch, mock.patch.dict("os.environ", {"connection_string": "x"}):
            sitepub.make_home_pictures("comicbook", card, page)
        self.assertEqual(card["strip"], f"/media/comicbook-html/{stems[0]}_strip_q62.webp")
        self.assertEqual(Image.open(BytesIO(box.data[f"{stems[0]}_strip_q62.webp"][0])).size, (780, 556))

    def test_small_news_photo(self):
        box, patch = self.service(["20270101_abc.png"])
        card = {"image": "/media/tomorrownewsphotos/20270101_abc_w1200_q82.webp"}
        with patch, mock.patch.dict("os.environ", {"connection_string": "x"}):
            sitepub.make_home_pictures("tomorrownews", card, "")
        self.assertEqual(card["small"], "/media/tomorrownewsphotos/20270101_abc_w620_q70.webp")

    def test_a_missing_picture_is_not_named_and_nothing_fails(self):
        _, patch = self.service([])
        page = "".join(f'<img data-full="https://x/comicbook-html/20270101_p{i}.png">' for i in range(6))
        news, comic = {"image": "/media/tomorrownewsphotos/gone_w1200_q82.webp"}, {}
        with patch, mock.patch.dict("os.environ", {"connection_string": "x"}):
            sitepub.make_home_pictures("tomorrownews", news, "")
            sitepub.make_home_pictures("comicbook", comic, page)
        self.assertNotIn("small", news)
        self.assertEqual(comic, {})


class Wording(unittest.TestCase):
    def test_genbox_titles_old_and_new(self):
        old = "Objective: by 2030, every country will do it.\n\nToday, the world adopts the Global Water Reuse Compact. More."
        self.assertEqual(home.genbox_title(old), "Global Water Reuse Compact")
        new = "Decision: From 2029, every city above 250,000 people must open public care hubs. More text."
        self.assertEqual(home.genbox_title(new), "From 2029, every city above 250,000 people must open public care hubs")

    def test_shorten_never_cuts_a_word(self):
        self.assertEqual(home.shorten("One two three four", 12), "One two...")
        self.assertEqual(home.shorten("First one here. Second one is long", 20), "First one here.")


class Planner(unittest.TestCase):
    def plan(self, files):
        return mock.patch.object(planner, "_get", side_effect=lambda p: files.get(p))

    def test_a_part_that_is_behind_gets_another_run(self):
        files = {"aiblog/index.json": {"latest": "2027-01-01T00:00:00"}, "home/aiblog.json": {"date": "2026-12-31"}}
        with self.plan(files):
            self.assertFalse(planner.needed("aiblog", date(2027, 1, 1)))
            self.assertTrue(planner.home_part_behind("aiblog"))
            files["home/aiblog.json"] = {"date": "2027-01-01"}
            self.assertFalse(planner.home_part_behind("aiblog"))
            files["comicbook/index.json"] = {"episodes": [{"date": "20270101"}]}
            files["home/comicbook.json"] = {"date": "2027-01-01"}
            self.assertFalse(planner.home_part_behind("comicbook"))


if __name__ == "__main__":
    unittest.main()
