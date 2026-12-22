"""Swapping files, bad/missing reports and Emby search, against in-process
servers that behave like Radarr, Sonarr and Emby over real HTTP: a rejected
release can still be grabbed, a non-upgrade stalls at import until forced,
and Emby leaves out any field that wasn't asked for."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import src.media_requests as media_requests
from src.emby import EmbyLibrary, dispatch_library_tool, library_tool_schemas, title_score
from src.media_releases import choose, clean_want, describe_want, file_meets, import_objections
from src.media_requests import (
    AVAILABLE, ERROR, NOT_FOUND, SEARCHING, WAITING, MediaRequests,
)
from tests.test_media_requests import FakeHandler, FakeJev, FakeLLM, Store

DAY = 86400
NOT_UPGRADE = ("Not an upgrade for existing movie file. Existing quality: Bluray-1080p. "
               "New Quality WEBDL-1080p.")


def iso(days):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + days * DAY))


def quality(name):
    res = name.rsplit("-", 1)[-1].rstrip("p")
    return {"quality": {"id": 1, "name": name, "resolution": int(res) if res.isdigit() else 0}}


def release(title, q="Bluray-1080p", rejections=("Existing file meets cutoff: Bluray-1080p",), **kw):
    return {"guid": f"guid-{title}", "indexerId": 1, "title": title, "quality": quality(q),
            "size": 8_000_000_000, "downloadAllowed": True, "rejected": bool(rejections),
            "rejections": list(rejections), "languages": [{"id": 1, "name": "English"}], **kw}


class ArrServer:
    """Enough of Radarr (kind 'movie') or Sonarr ('tv') for one title, id 7."""

    def __init__(self, kind):
        self.kind = kind
        self.calls, self.commands, self.found, self.candidates = [], [], [], []
        self.history, self.queued = [], []
        self.grab_status = 200
        self.item = {"id": 7, "title": "Heat", "year": 1995, "tmdbId": 949, "status": "released",
                     "monitored": True, "hasFile": True, "movieFileId": 1,
                     "movieFile": {"id": 1, "quality": quality("Bluray-1080p"), "size": 12e9,
                                   "sceneName": "Heat.1995.1080p.BluRay-OLD", "releaseGroup": "OLD",
                                   "languages": [{"name": "English"}], "dateAdded": iso(-100)}}
        self.episodes, self.files = [], []
        if kind == "tv":
            self.item = {"id": 7, "title": "Severance", "year": 2022, "tvdbId": 371980,
                         "status": "continuing", "monitored": True, "added": iso(-300),
                         "seasons": [{"seasonNumber": 1, "monitored": True},
                                     {"seasonNumber": 2, "monitored": True}]}

    def episode(self, season, number, file=None, days=-50, q="WEBDL-1080p"):
        eid = season * 100 + number
        self.episodes.append({"id": eid, "seasonNumber": season, "episodeNumber": number,
                              "airDateUtc": iso(days), "hasFile": bool(file),
                              "episodeFileId": file or 0})
        if file and all(f["id"] != file for f in self.files):
            self.files.append({"id": file, "seasonNumber": season, "quality": quality(q),
                               "size": 2e9, "dateAdded": iso(days), "releaseGroup": "OLD",
                               "languages": [{"name": "English"}]})
        return self

    async def handle(self, request):
        assert request.headers.get("X-Api-Key") == "key"
        path = request.path.removeprefix("/api/v3/")
        body = await request.json() if request.can_read_body else None
        q = dict(request.query)
        self.calls.append((request.method, path, body or q))
        if request.method == "POST" and path == "release":
            if self.grab_status != 200:
                return web.json_response({"message": "no"}, status=self.grab_status)
            picked = next(r for r in self.found if r["guid"] == body["guid"])
            self.grabbed(picked)
            return web.json_response(body)
        if request.method == "POST" and path == "command":
            self.commands.append(body)
            return web.json_response({"id": 1, "status": "queued"}, status=201)
        if request.method == "POST":  # adding a title
            self.item = {**body, "id": 7, "hasFile": False, "movieFileId": 0}
            self.item.pop("movieFile", None)
            return web.json_response(self.item, status=201)
        if request.method == "PUT":
            return web.json_response(body, status=202)
        lookup = {k: v for k, v in self.item.items() if k not in ("hasFile", "movieFile")}
        if getattr(self, "absent", False):
            lookup.pop("id")
        return web.json_response({
            "movie/lookup": [lookup], "series/lookup": [lookup],
            "movie/7": self.item, "series/7": self.item,
            "episode": self.episodes, "episodefile": self.files,
            "release": self.found, "queue/details": self.queued, "manualimport": self.candidates,
            "history/movie": self.history, "history/series": self.history,
            "qualityprofile": [{"id": 1}], "rootfolder": [{"path": "/m"}],
        }[path])

    def grabbed(self, r):
        did = f"DL{len(self.history)}"
        for eid in r.get("_eps") or [None]:
            row = {"id": len(self.history) + 1, "eventType": "grabbed", "sourceTitle": r["title"],
                   "downloadId": did, "data": {"guid": r["guid"]}}
            self.history.insert(0, {**row, "episodeId": eid} if eid else row)
            if getattr(self, "grabbed_quietly", False):
                continue  # the real queue lags a grab by up to a minute
            self.queued.append({"downloadId": did, "episodeId": eid, "status": "downloading",
                                "trackedDownloadStatus": "ok", "trackedDownloadState": "downloading",
                                "quality": r["quality"]})

    def stall(self, *candidates):
        for row in self.queued:
            row.update(status="completed", trackedDownloadStatus="warning",
                       trackedDownloadState="importBlocked")
        self.candidates = list(candidates)

    def land(self, file_id=2, q="Bluray-2160p", download=None, name=""):
        """A movie download imports."""
        download = download or self.history[0]["downloadId"]
        self.queued = [r for r in self.queued if r["downloadId"] != download]
        self.history.insert(0, {"id": 500 + len(self.history), "eventType": "downloadFolderImported",
                                "downloadId": download, "sourceTitle": name})
        self.item.update(hasFile=True, movieFileId=file_id, movieFile={
            "id": file_id, "quality": quality(q), "size": 5e9, "sceneName": name,
            "languages": [{"name": "English"}], "dateAdded": iso(0.01)})

    def fail(self):
        did = self.queued.pop()["downloadId"]
        self.history.insert(0, {"id": 900 + len(self.history), "eventType": "downloadFailed",
                                "downloadId": did, "sourceTitle": "x"})

    def grabs(self):
        return [h["sourceTitle"] for h in self.history if h["eventType"] == "grabbed"]

    def posted(self, name):
        return [c for c in self.commands if c["name"] == name]


class EmbyServer:
    def __init__(self, items=(), episodes=()):
        self.items, self.eps, self.similar, self.posts = list(items), list(episodes), [], []
        self.down = False

    async def handle(self, request):
        if self.down:
            return web.Response(status=503)
        if request.headers.get("X-Emby-Token") != "ekey" or "api_key" in request.query:
            return web.Response(status=401)
        path, q = request.path.removeprefix("/emby/"), request.query
        if request.method == "POST":
            self.posts.append(path)
            return web.Response(status=204)
        if path == "Users/Query":
            return web.json_response({"Items": [
                {"Id": "u1", "Name": "bot"},
                {"Id": "u2", "Name": "root", "Policy": {"IsAdministrator": True}}]})
        if path.endswith("/Similar"):
            assert q["UserId"] == "u1"
            return web.json_response({"Items": [{"Id": i} for i in self.similar]})
        assert path == "Users/u1/Items", path
        kinds = q["IncludeItemTypes"].split(",")
        if kinds == ["Person"]:
            return web.json_response({"Items": [{"Id": "p1", "Name": "Al Pacino"}]})
        pool = self.eps if kinds == ["Episode"] else self.items
        if "PersonIds" in q:
            pool = [i for i in pool if q["PersonIds"] in i.get("_people", ())]
        if q.get("SortOrder") == "Descending":
            pool = sorted(pool, key=lambda i: i.get("DateCreated", ""), reverse=True)
        start = int(q.get("StartIndex", 0))
        always = {"Id", "Name", "Type", "SeriesId", "IndexNumber", "IndexNumberEnd",
                  "ParentIndexNumber", "LocationType"}
        shown = always | set(q.get("Fields", "").split(","))
        return web.json_response({"Items": [
            {k: v for k, v in i.items() if k in shown} for i in pool[start:start + int(q.get("Limit", 9999))]]})


def title(id, name, year, type="Movie", genres=(), rating=7.0, overview="", days=-100, **kw):
    return {"Id": id, "Name": name, "ProductionYear": year, "Type": type, "Genres": list(genres),
            "CommunityRating": rating, "Overview": overview, "DateCreated": iso(days),
            "RunTimeTicks": 100 * 600_000_000, **kw}


CATALOG = [
    title("1", "Heat", 1995, genres=["Crime", "Drama"], rating=8.2, _people=["p1"],
          overview="A crew of thieves plans one last heist.", ProviderIds={"Tmdb": "949"}),
    title("2", "Paddington 2", 2017, genres=["Comedy", "Family"], rating=7.8),
    title("3", "Heathers", 1989, genres=["Comedy"], rating=7.1),
    title("4", "Severance", 2022, "Series", ["Science Fiction", "Drama"], 8.4, days=-500,
          ProviderIds={"Tvdb": "371980"}),
    title("5", "Home Video", 2020, genres=["Comedy"], rating=10.0),
]


@pytest.fixture
async def world(tmp_path):
    """Everything wired: world(kind, reply) → namespace with servers and bot."""
    started = []

    async def serve(fake):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", fake.handle)
        server = TestServer(app)
        await server.start_server()
        started.append(server)
        return str(server.make_url("")).rstrip("/")

    async def build(kind="movie", reply=None, intent="request", emby=None):
        arr = ArrServer(kind)
        prefix = "radarr" if kind == "movie" else "sonarr"
        store = Store(media_requests_enabled=True, media_request_groups=["g1"])
        store[f"{prefix}_url"], store[f"{prefix}_api_key"] = await serve(arr), "key"
        if emby is not None:
            store.update(emby_url=await serve(emby), emby_api_key="ekey", emby_user_id="u1")
        h = FakeHandler()
        library = EmbyLibrary(store)
        mr = MediaRequests(
            settings_store=store, llm=FakeLLM(reply or {}), jev=FakeJev(intent=intent),
            signal_pool=SimpleNamespace(for_phone=lambda p: h, default=lambda: h),
            state_path=str(tmp_path / "state.json"), library=library)
        started.extend(SimpleNamespace(close=c) for c in (
            lambda: mr.arr(kind).close(), lambda: library._session and library._session.close()))
        return SimpleNamespace(arr=arr, emby=emby, mr=mr, h=h, store=store, library=library)

    yield build
    for s in reversed(started):
        if (closing := s.close()) is not None:
            await closing


def ask(title="Heat", type="movie", **kw):
    return {"requests": [{"title": title, "type": type, **kw}]}


# ── picking a release ───────────────────────────────────────────────────


def test_choose_ignores_only_have_a_file_rejections():
    picks = dict(want={}, current={"quality": quality("Bluray-1080p"), "releaseGroup": "OLD"},
                 avoid={"tried1080p"}, broken=False, any_quality=True)
    found = [
        release("Tried 1080p"), release("Few.Seeds", rejections=["Not enough seeders: 0"]),
        release("Blocked", rejections=["Existing file meets cutoff: x", "Release is blocklisted"]),
        release("Low", "WEBDL-720p"), release("NoMap", downloadAllowed=False),
        release("4K", "Bluray-2160p", ["Bluray-2160p is not wanted in profile"]),
        release("Good.One"),
    ]
    assert [r["title"] for r in choose(found, **picks)] == ["Good.One"]
    # A corrupt file is worse than a lower-quality one, as a last resort.
    assert [r["title"] for r in choose(found, **{**picks, "broken": True})] == ["Good.One", "Low"]
    # Naming 4K overrides the profile, unless the admin said otherwise.
    named = {**picks, "want": {"resolution": 2160}}
    assert [r["title"] for r in choose(found, **named)] == ["4K"]
    assert choose(found, **{**named, "any_quality": False}) == []


def test_choose_matches_editions_words_and_groups():
    base = dict(current={"releaseGroup": "OLD"}, avoid=set(), broken=False, any_quality=True)
    cuts = [release("Heat.1995.1080p"), release("Heat.1995.Directors.Cut.1080p"),
            release("Heat.1995.EXTENDED.1080p", edition="Extended")]
    for asked, got in (("director's cut", 1), ("Director’s Cut", 1), ("extended edition", 2)):
        assert choose(cuts, want={"edition": asked}, **base) == [cuts[got]]
    hdr = [release("A.2160p"), release("B.2160p.DV.HDR10"), release("C.DVDRip")]
    assert choose(hdr, want={"prefer": ["Dolby Vision"]}, **base)[0]["title"].startswith("B")
    assert choose(hdr, want={"language": "French"}, **base) == []
    # Same group's other upload is probably the same bad encode.
    groups = [release("X-OLD", releaseGroup="OLD"), release("X-NEW", releaseGroup="NEW")]
    assert choose(groups, want={}, **{**base, "broken": True})[0]["title"] == "X-NEW"


def test_wants_and_import_objections():
    assert clean_want({"resolution": "4K", "edition": "", "prefer": "x"}) == {"resolution": 2160}
    assert clean_want({"resolution": 1080, "language": "English"}) == {
        "resolution": 1080, "language": "English"}
    assert describe_want({}) == "another copy" and describe_want({"resolution": 2160}) == "a 4K copy"
    assert describe_want({"edition": "extended cut"}) == "an extended cut copy"
    have = {"quality": quality("Bluray-1080p"), "edition": "Theatrical"}
    assert file_meets(have, {"resolution": 1080, "edition": "theatrical cut"})
    assert not file_meets(have, {"resolution": 2160})

    def c(*reasons, q=True):
        return {"quality": q and quality("a"), "rejections": [{"reason": r} for r in reasons]}
    assert import_objections(c(NOT_UPGRADE))[0]
    assert not import_objections(c(NOT_UPGRADE, "Sample"))[0]
    assert not import_objections(c("Episode file on disk contains more episodes than this file contains"))[0]
    assert not import_objections(c())[0] and not import_objections(c(NOT_UPGRADE, q=False))[0]


# ── swapping a movie ────────────────────────────────────────────────────


async def test_4k_request_swaps_and_only_checks_off_when_the_file_changes(world):
    w = await world(reply=ask(action="add", resolution=2160))
    w.arr.found = [release("Other.Movie.2160p", "Bluray-2160p", mappedMovieId=99),
                   release("Heat.2160p", "Bluray-2160p",
                           ["Bluray-2160p is not wanted in profile"], mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat in 4k", "g1", 1)
    assert w.h.reactions == [SEARCHING, WAITING]
    assert "a 4K copy of Heat (1995): Bluray-2160p, 8.0 GB" in w.h.messages[0]
    assert ("POST", "release", {"guid": "guid-Heat.2160p", "indexerId": 1}) in w.arr.calls

    await w.mr.check_pending()  # the old file is still there: not done
    assert w.h.reactions == [SEARCHING, WAITING] and len(w.mr.pending) == 1
    w.arr.land()
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE and w.mr.pending == []


async def test_version_already_there_gets_the_usual_reply(world):
    w = await world(reply=ask(action="version", resolution=1080))
    await w.mr.handle(w.h, "a", "heat in 1080p", "g1", 1)
    assert "has been on the server since" in w.h.messages[0]
    assert not any(c[:2] == ("GET", "release") for c in w.arr.calls)


async def test_versions_switched_off_is_a_plain_request(world):
    w = await world(reply=ask(action="broken", resolution=2160))
    w.store["media_versions_enabled"] = False
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    assert w.h.reactions == [NOT_FOUND] and "turned off" in w.h.messages[0]
    w.mr.llm = FakeLLM(ask(resolution=2160))
    await w.mr.handle(w.h, "a", "heat in 4k", "g1", 2)
    assert w.h.reactions[-1] == AVAILABLE and not any(c[1] == "release" for c in w.arr.calls)


async def test_non_upgrade_is_imported_by_hand_once(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("Heat.1080p.NEW", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    good = {"path": "/d/heat.mkv", "movie": {"id": 7}, "size": 9, "quality": quality("WEBDL-1080p"),
            "languages": [{"id": 1}], "releaseGroup": "NEW", "indexerFlags": 0,
            "rejections": [{"reason": NOT_UPGRADE, "type": "permanent"}]}
    sample = {**good, "path": "/d/sample.mkv", "size": 1, "rejections": [{"reason": "Sample"}]}
    w.arr.stall(sample, good)
    await w.mr.check_pending()
    await w.mr.check_pending()  # the command is still running
    [cmd] = w.arr.posted("ManualImport")
    assert cmd["importMode"] == "auto" and cmd["files"] == [{
        "path": "/d/heat.mkv", "quality": good["quality"], "languages": [{"id": 1}],
        "releaseGroup": "NEW", "indexerFlags": 0, "movieId": 7,
        "downloadId": w.arr.history[0]["downloadId"]}]
    assert w.h.reactions[-1] == WAITING


async def test_other_import_objections_go_to_a_human(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("Heat.1080p.NEW", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.arr.stall({"path": "/d/a.mkv", "movie": {"id": 7}, "quality": quality("a"),
                 "rejections": [{"reason": NOT_UPGRADE}, {"reason": "No audio tracks detected"}]})
    w.store["media_alert_recipient"] = "+1678"
    await w.mr.check_pending()
    await w.mr.check_pending()
    assert not w.arr.posted("ManualImport") and len(w.h.dms) == 1
    assert "No audio tracks detected" in w.h.dms[0]


async def test_reporting_a_bad_copy_again_moves_on_then_runs_out(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("Heat.1995.1080p.BluRay-OLD", mappedMovieId=7),
                   release("Second", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    assert w.arr.history[0]["sourceTitle"] == "Second"
    # It landed, and it's bad too.
    w.arr.item.update(movieFileId=2, movieFile={**w.arr.item["movieFile"], "id": 2})
    w.arr.queued.clear()
    await w.mr.check_pending()
    await w.mr.handle(w.h, "a", "still corrupted", "g1", 2)
    assert w.h.reactions[-1] == NOT_FOUND and "The current one stays" in w.h.messages[-1]
    assert w.mr.pending == [] and len(w.arr.history) == 1


async def test_failed_download_tries_another_release_then_gives_up(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release(n, mappedMovieId=7) for n in ("One", "Two")]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.arr.fail()
    await w.mr.check_pending()
    assert [h["sourceTitle"] for h in w.arr.history if h["eventType"] == "grabbed"] == ["Two", "One"]
    assert w.mr.pending[0]["items"][0]["swap"]["old"] == [1]
    w.arr.fail()
    await w.mr.check_pending()
    assert w.h.reactions[-1] == NOT_FOUND and w.mr.pending == []
    assert "The current one is still there" in w.h.messages[-1]


async def test_vanished_download_is_given_up_on(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.arr.queued.clear()  # removed by hand: no event is ever written
    await w.mr.check_pending()
    assert w.mr.pending  # could just be the download client restarting
    w.mr.pending[0]["items"][0]["swap"]["seen"] -= 2 * DAY
    await w.mr.check_pending()
    assert "disappeared" in w.h.messages[-1] and w.mr.pending == []


async def test_two_people_reporting_the_same_file_share_a_download(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7), release("Two", mappedMovieId=7)]
    await asyncio.gather(w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1),
                         w.mr.handle(w.h, "b", "heat won't play", "g1", 2))
    assert len(w.arr.history) == 1 and len(w.mr.pending) == 2
    assert "already on its way" in w.h.messages[-1]
    w.arr.item["movieFileId"] = 2
    await w.mr.check_pending()
    assert w.h.reactions[-2:] == [AVAILABLE, AVAILABLE]


async def test_copy_that_landed_but_is_not_checked_off_yet_can_be_reported(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7), release("Two", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.arr.queued.clear()
    w.arr.item.update(movieFileId=2, movieFile={**w.arr.item["movieFile"], "id": 2})
    await w.mr.handle(w.h, "a", "still corrupted", "g1", 2)
    assert [h["sourceTitle"] for h in w.arr.history] == ["Two", "One"]


async def test_slow_release_search_does_not_hold_up_other_titles(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7)]
    gate, arr = asyncio.Event(), w.mr.arr("movie")
    real = arr.releases

    async def slow(**target):
        await gate.wait()
        return await real(**target)
    arr.releases = slow
    waiting = asyncio.create_task(w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1))
    await asyncio.sleep(0.1)
    assert w.h.reactions == [SEARCHING] and not w.mr._lock.locked()
    # Asked again before the queue shows the first: same download.
    second = asyncio.create_task(w.mr.handle(w.h, "b", "heat is corrupted", "g1", 2))
    w.arr.grabbed_quietly = True
    gate.set()
    await asyncio.gather(waiting, second)
    assert len(w.arr.history) == 1 and len(w.mr.pending) == 2


async def test_grab_refused_everywhere(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7), release("Two", mappedMovieId=7)]
    w.arr.grab_status = 409  # the indexer won't hand it over
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    assert w.h.reactions[-1] == NOT_FOUND
    w.arr.grab_status = 500  # bad NZB or no download client: Radarr itself is up
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 2)
    assert w.h.reactions[-1] == NOT_FOUND and "none of them would download" in w.h.messages[-1]
    assert w.mr.pending == []


async def test_new_movie_in_4k_falls_back_to_the_usual_quality(world):
    w = await world(reply=ask(resolution=2160))
    w.arr.absent = True
    w.arr.found = [release("Heat.1080p", rejections=(), mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "add heat in 4k", "g1", 1)
    added = next(c[2] for c in w.arr.calls if c[:2] == ("POST", "movie"))
    assert added["addOptions"] == {"searchForMovie": False}
    assert w.arr.posted("MoviesSearch") and "couldn't find a 4K copy" in w.h.messages[0]
    assert w.h.reactions[-1] == WAITING and "swap" not in w.mr.pending[0]["items"][0]


# ── what must never replace a good file, or claim it did ────────────────


def candidate(q="Bluray-2160p", *reasons, **kw):
    return {"path": "/d/a.mkv", "movie": {"id": 7}, "size": 9, "quality": quality(q),
            "rejections": [{"reason": r} for r in reasons or (NOT_UPGRADE,)], **kw}


async def test_mislabelled_release_does_not_replace_the_good_file(world):
    w = await world(reply=ask(action="version", resolution=2160))
    w.arr.found = [release("Heat.2160p", "Bluray-2160p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat in 4k", "g1", 1)
    w.arr.stall(candidate("WEBDL-720p"))  # measured, not claimed
    await w.mr.check_pending()
    assert not w.arr.posted("ManualImport") and "won't import" in w.h.messages[-1]
    w.mr.pending[0]["items"][0]["swap"].pop("told")
    w.arr.stall(candidate("Bluray-2160p"))
    await w.mr.check_pending()
    assert len(w.arr.posted("ManualImport")) == 1


async def test_bonus_feature_never_goes_in_as_the_movie(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("Heat.NEW", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    extra = candidate("Bluray-1080p", path="/d/Making of.mkv", size=2)
    for why in ([{"reason": "Not enough free space"}], []):
        w.arr.stall(candidate(size=60, path="/d/heat.mkv") | {"rejections": why}, extra)
        await w.mr.check_pending()
    assert not w.arr.posted("ManualImport")


async def test_different_versions_do_not_share_a_download(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("Heat.1080p.NEW", mappedMovieId=7),
                   release("Heat.2160p", "Bluray-2160p", mappedMovieId=7),
                   release("Heat.Directors.Cut.1080p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.mr.llm = FakeLLM(ask(action="version", resolution=2160))
    await w.mr.handle(w.h, "b", "heat in 4k", "g1", 2)
    w.mr.llm = FakeLLM(ask(action="version", edition="director's cut"))
    await w.mr.handle(w.h, "c", "heat director's cut", "g1", 3)
    assert w.arr.grabs() == ["Heat.Directors.Cut.1080p", "Heat.2160p", "Heat.1080p.NEW"]
    # The first to land answers only the person who'd take any copy.
    w.arr.land(2, "Bluray-1080p", "DL0", "Heat.1080p.NEW")
    await w.mr.check_pending()
    assert [e["author"] for e in w.mr.pending] == ["b", "c"]
    w.arr.land(3, "Bluray-2160p", "DL1", "Heat.2160p")
    await w.mr.check_pending()
    assert [e["author"] for e in w.mr.pending] == ["c"]


async def test_download_stuck_at_import_is_not_joined(world):
    w = await world("tv", tv(action="broken", seasons=[2], episodes=[3]))
    w.arr.episode(2, 3, file=23).episode(2, 4)
    pack = tv_release("S02.Pack", [3, 4], pack=True)
    w.arr.grabbed(pack)
    w.arr.stall()
    # Nothing but the queued pack stands in the replacement's way.
    w.arr.found = [tv_release("S02E03.NEW", [3], rejections=["Release in queue already meets cutoff: WEBDL-1080p"])]
    await w.mr.handle(w.h, "a", "severance s2e3 is corrupted", "g1", 1)
    assert w.arr.grabs()[0] == "S02E03.NEW"
    # Same for one that's still going but already delivered this episode.
    w.arr.history = [{"id": 1, "eventType": "downloadFolderImported", "downloadId": "P", "episodeId": 203}]
    w.arr.queued = [{"downloadId": "P", "episodeId": 203, "status": "completed",
                     "trackedDownloadState": "importing", "quality": quality("WEBDL-1080p")}]
    w.mr._swaps.clear()
    w.mr.pending.clear()
    await w.mr.handle(w.h, "a", "severance s2e3 is corrupted", "g1", 2)
    assert w.arr.grabs() == ["S02E03.NEW"]


def test_language_outside_the_profile_is_allowed_only_when_asked_for():
    fr = release("Heat.FRENCH", rejections=["Original Language (English) is wanted, but found French"],
                 languages=[{"name": "French"}])
    base = dict(current={}, avoid=set(), broken=True, any_quality=True)
    assert choose([fr], want={"language": "French"}, **base) == [fr]
    assert choose([fr], want={}, **base) == [] and choose([fr], want={"language": "German"}, **base) == []
    assert describe_want({"prefer": ["HDR"]}) == "an HDR copy" and describe_want({"prefer": ["UHD"]}) == "a UHD copy"


async def test_no_release_with_the_preferred_format_keeps_the_file(world):
    w = await world(reply=ask(action="version", prefer=["Dolby Vision"]))
    w.arr.item["movieFile"]["quality"] = quality("Bluray-2160p")
    w.arr.found = [release("Heat.720p", "WEBDL-720p", mappedMovieId=7),
                   release("Heat.2160p", "Bluray-2160p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat in dolby vision", "g1", 1)
    assert w.arr.grabs() == [] and "Couldn't find a Dolby Vision copy" in w.h.messages[0]
    w.arr.found += [release("Heat.720p.DV", "WEBDL-720p", mappedMovieId=7),
                    release("Heat.2160p.DV", "Bluray-2160p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat in dolby vision", "g1", 2)
    assert w.arr.grabs() == ["Heat.2160p.DV"]


async def test_season_request_leaves_matching_episodes_alone(world):
    w = await world("tv", tv(action="add", seasons=[2], resolution=1080))
    for n in range(1, 10):
        w.arr.episode(2, n, file=20 + n)
    w.arr.episode(2, 10)
    w.arr.found = [tv_release("S02.Pack", list(range(1, 11)), pack=True),
                   tv_release("S02E10", [10], rejections=())]
    await w.mr.handle(w.h, "a", "add severance season 2 in 1080p", "g1", 1)
    assert set(w.arr.grabs()) == {"S02E10"}
    # Too many to go one by one: a pack, but only the lacking ones may be forced.
    w = await world("tv", tv(action="version", seasons=[2], resolution=1080))
    for n in range(1, 10):
        w.arr.episode(2, n, file=20 + n, q="WEBDL-1080p" if n < 3 else "WEBDL-720p")
    w.arr.found = [tv_release("S02.Pack", list(range(1, 10)), pack=True)]
    await w.mr.handle(w.h, "a", "severance s2 in 1080p", "g1", 1)
    assert w.mr.pending[-1]["items"][0]["swap"]["eps"] == [200 + n for n in range(3, 10)]


async def test_undeliverable_copy_does_not_block_the_next_report(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7), release("Two", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1)
    w.arr.stall(candidate("Bluray-1080p", "No audio tracks detected"))
    await w.mr.check_pending()
    await w.mr.handle(w.h, "b", "heat is still corrupted", "g1", 2)
    assert w.arr.grabs() == ["Two", "One"]


async def test_unaired_part_of_a_version_request_is_kept(world):
    w = await world("tv", tv(action="add", seasons=[2], episodes=[3, 4], resolution=1080))
    w.arr.episode(2, 3, file=23, q="WEBDL-720p").episode(2, 4, days=4)
    w.arr.found = [tv_release("S02E03", [3])]
    await w.mr.handle(w.h, "a", "severance s2e3 and 4 in 1080p", "g1", 1)
    assert "doesn't air until" in w.h.messages[0]
    assert ("PUT", "episode/monitor", {"episodeIds": [204], "monitored": True}) in w.arr.calls
    assert w.mr.pending[0]["items"][-1]["episodes"] == [204]
    w = await world("tv", tv(action="add", seasons=[1, 2], resolution=2160))
    w.arr.episode(1, 1, file=11).episode(2, 1, days=30)
    r = tv_release("S01", [1], season=1, pack=True)
    r["quality"] = quality("WEBDL-2160p")
    w.arr.found = [r]
    await w.mr.handle(w.h, "a", "severance s1-2 in 4k", "g1", 1)
    assert "season 2 doesn't start airing until" in w.h.messages[0]
    assert w.mr.pending[-1]["items"][-1]["seasons"] == [2]


async def test_adding_in_1080p_leaves_a_4k_file_alone(world):
    w = await world(reply=ask(action="add", resolution=1080))
    w.arr.item["movieFile"]["quality"] = quality("Bluray-2160p")
    w.arr.found = [release("Heat.1080p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "add heat in 1080p", "g1", 1)
    assert w.arr.grabs() == [] and "already on the server in Bluray-2160p" in w.h.messages[0]
    w.mr.llm = FakeLLM(ask(action="version", resolution=1080))
    await w.mr.handle(w.h, "a", "replace it with 1080p", "g1", 2)
    assert w.arr.grabs() == ["Heat.1080p"]


# ── outages, restarts and giving up ─────────────────────────────────────


async def test_started_swap_survives_another_titles_outage(world):
    w = await world(reply={"requests": [
        {"title": "Heat", "type": "movie", "action": "broken"}, {"title": "Severance", "type": "tv"}]})
    w.store.update(sonarr_url="http://127.0.0.1:9", sonarr_api_key="k")
    w.arr.found = [release(n, mappedMovieId=7) for n in ("One", "Two", "Three")]
    await w.mr.handle(w.h, "a", "heat is corrupted, and add severance", "g1", 1)
    assert w.h.reactions[-1] == ERROR and w.mr.pending[0]["items"]
    for _ in range(3):
        w.arr.land(name="One") if w.arr.queued else None
        await w.mr.check_pending()
    assert w.arr.grabs() == ["One"] and w.mr.pending[0]["items"][0]["done"]
    assert w.h.reactions[-1] == ERROR  # Severance is still owed
    await w.mr.arr("tv").close()


async def test_outage_is_announced_once_while_the_other_service_works(world):
    w = await world(reply={"requests": [{"title": "Heat", "type": "movie"}, {"title": "Severance", "type": "tv"}]})
    w.store.update(sonarr_url="http://127.0.0.1:9", sonarr_api_key="k", media_alert_recipient="+1678")
    w.arr.item.update(hasFile=False, movieFileId=0)
    await w.mr.handle(w.h, "a", "add heat and severance", "g1", 1)
    for _ in range(3):
        await w.mr.check_pending()
    assert len(w.h.dms) == 1
    await w.mr.arr("tv").close()


async def test_shared_failure_is_said_once(world):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7)]
    for n, who in enumerate("abc"):
        await w.mr.handle(w.h, who, "heat is corrupted", "g1", n)
    w.arr.fail()
    searches = [c[:2] for c in w.arr.calls].count(("GET", "release"))
    w.h.messages.clear()
    await w.mr.check_pending()
    assert len(w.h.messages) == 1 and w.h.reactions[-3:] == [NOT_FOUND] * 3 and w.mr.pending == []
    assert [c[:2] for c in w.arr.calls].count(("GET", "release")) == searches + 1


async def test_request_survives_a_restart_mid_search(world, tmp_path):
    w = await world(reply=ask(action="broken"))
    w.arr.found = [release("One", mappedMovieId=7), release("Two", mappedMovieId=7)]
    arr, real = w.mr.arr("movie"), w.mr.arr("movie").releases

    async def hang(**kw):
        await asyncio.sleep(60)
    arr.releases = hang
    task = asyncio.create_task(w.mr.handle(w.h, "a", "heat is corrupted", "g1", 1))
    await asyncio.sleep(0.1)
    await w.mr.check_pending()  # leaves a request that's being answered alone
    assert w.h.reactions == [SEARCHING]
    saved = json.loads(w.mr.state_path.read_text())
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    arr.releases, w.mr.pending = real, saved
    await w.mr.check_pending()
    assert w.arr.grabs() == ["One"] and w.h.reactions[-1] == WAITING
    # Had the copy landed before the restart, the report is about the old file.
    w.arr.land(name="One")
    w.mr.pending = saved
    saved[0].update(items=[], retry=[{**saved[0]["retry"][0]}] if saved[0]["retry"] else [
        {"title": "Heat", "type": "movie", "year": None, "seasons": None, "action": "broken", "want": {},
         "asked": time.time() - 5}])
    w.mr._swaps.clear()
    await w.mr.check_pending()
    assert w.arr.grabs() == ["One"] and w.mr.pending == []


async def test_new_movie_falls_back_when_the_version_fails_to_download(world):
    w = await world(reply=ask(resolution=2160))
    w.arr.absent = True
    w.arr.found = [release("Heat.2160p", "Bluray-2160p", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "add heat in 4k", "g1", 1)
    w.arr.fail()
    await w.mr.check_pending()
    assert w.arr.posted("MoviesSearch") and "usual quality instead" in w.h.messages[-1]
    w.arr.item["hasFile"] = True
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE and w.mr.pending == []


async def test_partly_imported_pack_says_what_is_left(world):
    w = await world("tv", tv(action="version", seasons=[2], resolution=1080))
    w.arr.episode(2, 1, file=21, q="WEBDL-720p").episode(2, 2, file=22, q="WEBDL-720p")
    w.arr.found = [tv_release("S02.Pack", [1, 2], pack=True)]
    await w.mr.handle(w.h, "a", "severance s2 in 1080p", "g1", 1)
    did = w.arr.history[0]["downloadId"]
    w.arr.history.insert(0, {"id": 99, "eventType": "downloadFolderImported", "downloadId": did, "episodeId": 201})
    w.arr.episodes[0]["episodeFileId"] = 31
    w.arr.queued.clear()
    w.mr.pending[0]["items"][0]["swap"]["seen"] -= 2 * DAY
    await w.mr.check_pending()
    assert "Replaced 1 of 2 episodes" in w.h.messages[-1] and "not S02E02" in w.h.messages[-1]
    assert w.h.reactions[-1] == AVAILABLE and w.mr.pending == []


async def test_only_episodes_not_in_that_version_are_swapped(world):
    w = await world("tv", tv(action="version", seasons=[2], episodes=[1, 2], resolution=2160))
    w.arr.episode(2, 1, file=21, q="WEBDL-2160p").episode(2, 2, file=22)
    r = tv_release("S02E02.2160p", [2])
    r["quality"] = quality("WEBDL-2160p")
    w.arr.found = [r]
    await w.mr.handle(w.h, "a", "severance s2e1-2 in 4k", "g1", 1)
    assert [c[2] for c in w.arr.calls if c[:2] == ("GET", "release")] == [{"episodeId": "202"}]


async def test_leftover_episode_of_a_multi_season_request_completes(world):
    w = await world("tv", tv(action="version", seasons=[1, 2], resolution=2160))
    w.arr.episode(1, 1, file=11).episode(2, 1, file=21).episode(2, 2)
    pack = tv_release("S01.2160p", [1], season=1, pack=True)
    pack["quality"] = quality("WEBDL-2160p")
    w.arr.found = [pack]
    await w.mr.handle(w.h, "a", "severance s1-2 in 4k", "g1", 1)
    left = w.mr.pending[0]["items"][-1]
    assert left["episodes"] == [202]
    w.arr.episodes[2]["hasFile"] = True
    await w.mr.check_pending()
    assert left["done"]


async def test_show_with_a_quality_is_only_questioned_when_files_would_go(world):
    w = await world("tv", tv(resolution=1080))
    w.arr.episode(1, 1).episode(2, 1)
    await w.mr.handle(w.h, "a", "add severance in 1080p", "g1", 1)
    assert w.arr.posted("SeriesSearch") and "usual quality" in w.h.messages[0]
    for e in w.arr.episodes:
        e.update(hasFile=True, episodeFileId=e["id"])
        w.arr.files.append({"id": e["id"], "seasonNumber": e["seasonNumber"], "quality": quality("WEBDL-1080p")})
    await w.mr.handle(w.h, "a", "add severance in 1080p", "g1", 2)
    assert w.h.reactions[-1] == AVAILABLE
    w.mr.llm = FakeLLM(tv(action="version", resolution=2160))
    await w.mr.handle(w.h, "a", "severance in 4k", "g1", 3)
    assert w.h.messages[-1].startswith("Which season")
    w.mr.llm = FakeLLM(tv(action="version", resolution=2160, seasons="all"))
    w.arr.found = [release("junk")]
    await w.mr.handle(w.h, "a", "all of it", "g1", 4)
    assert [c[2]["seasonNumber"] for c in w.arr.calls if c[:2] == ("GET", "release")] == ["1", "2"]


# ── episodes ────────────────────────────────────────────────────────────


def tv(**kw):
    return ask("Severance", "tv", **kw)


def tv_release(name, eps, season=2, pack=False, **kw):
    return release(name, "WEBDL-1080p", mappedSeriesId=7, episodeRequested=True, fullSeason=pack,
                   seasonNumbers=[season], mappedEpisodeNumbers=eps,
                   _eps=[season * 100 + n for n in eps], **kw)


async def test_corrupted_episode_swaps_just_that_one(world):
    w = await world("tv", tv(action="broken", seasons=[2], episodes=[4]))
    w.arr.episode(2, 3, file=23).episode(2, 4, file=24)
    w.arr.found = [tv_release("S02.Pack", [3, 4], pack=True), tv_release("S02E03-E04", [3, 4]),
                   tv_release("S02E04.NEW", [4])]
    await w.mr.handle(w.h, "a", "severance s2e4 is corrupted", "g1", 1)
    assert ("GET", "release", {"episodeId": "204"}) in w.arr.calls
    assert w.arr.history[0]["sourceTitle"] == "S02E04.NEW" and "S02E04" in w.h.messages[0]
    w.arr.episodes[0]["episodeFileId"] = 99  # a different episode changing means nothing
    await w.mr.check_pending()
    assert w.h.reactions[-1] == WAITING
    w.arr.episodes[1]["episodeFileId"] = 25
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE


async def test_two_part_file_is_replaced_whole(world):
    w = await world("tv", tv(action="broken", seasons=[2], episodes=[1]))
    w.arr.episode(2, 1, file=21).episode(2, 2, file=21)
    w.arr.found = [
        tv_release("S02E01", [1], rejections=["Episode file on disk contains more episodes than this release contains"]),
        tv_release("S02E01-E02", [1, 2])]
    await w.mr.handle(w.h, "a", "severance s2e1 is corrupted", "g1", 1)
    assert {h["sourceTitle"] for h in w.arr.history} == {"S02E01-E02"}
    assert w.mr.pending[0]["items"][0]["swap"]["eps"] == [201, 202]


async def test_season_version_wants_a_single_season_pack(world):
    w = await world("tv", tv(action="version", seasons=[2], resolution=1080))
    w.arr.episode(2, 1, file=21, q="WEBDL-720p").episode(2, 2, file=22, q="WEBDL-720p").episode(2, 3, days=9)
    multi = tv_release("S01-S02", [1, 2], pack=True)
    multi["seasonNumbers"] = [1, 2]
    w.arr.found = [multi, tv_release("S02E01", [1]), tv_release("S02.Pack", [1, 2], pack=True)]
    await w.mr.handle(w.h, "a", "severance s2 in 1080p", "g1", 1)
    assert w.arr.history[0]["sourceTitle"] == "S02.Pack"
    assert w.mr.pending[0]["items"][0]["swap"]["eps"] == [201, 202]  # not the unaired one
    # Only the blocked, not-an-upgrade episode is forced; a stranger's file isn't.
    def cand(eid, reason, series=7):
        return {"path": f"/{eid}", "series": {"id": series}, "episodes": [{"id": eid}],
                "quality": quality("WEBDL-1080p"), "rejections": [{"reason": reason}]}
    up = NOT_UPGRADE.replace("movie file", "episode file(s)")
    w.arr.stall(cand(201, up), cand(202, "Sample"), cand(303, up), cand(201, up, series=8))
    await w.mr.check_pending()
    [cmd] = w.arr.posted("ManualImport")
    assert [f["path"] for f in cmd["files"]] == ["/201"] and cmd["files"][0]["episodeIds"] == [201]


async def test_missing_episode_is_searched_and_tracked_alone(world):
    w = await world("tv", tv(action="missing", seasons=[2], episodes=[4]))
    w.arr.episode(2, 3).episode(2, 4)
    await w.mr.handle(w.h, "a", "severance s2e4 is missing", "g1", 1)
    assert w.arr.posted("EpisodeSearch") == [{"name": "EpisodeSearch", "episodeIds": [204]}]
    assert ("PUT", "episode/monitor", {"episodeIds": [204], "monitored": True}) in w.arr.calls
    assert w.h.reactions == [WAITING] and w.h.messages == []
    w.arr.episodes[1]["hasFile"] = True  # episode 3 still isn't there
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE


async def test_named_episodes_wait_for_the_unaired_one(world):
    w = await world("tv", tv(seasons=[2], episodes=[5, 6]))
    w.arr.episode(2, 5, file=25).episode(2, 6, days=4)
    await w.mr.handle(w.h, "a", "add severance s2e5 and s2e6", "g1", 1)
    await w.mr.check_pending()
    assert w.h.reactions == [WAITING] and w.mr.pending[0]["items"][0]["next_check"] > time.time() + 3 * DAY


async def test_missing_episode_that_has_not_aired(world):
    w = await world("tv", tv(action="missing", seasons=[2], episodes=[9]))
    w.arr.episode(2, 9, days=9)
    await w.mr.handle(w.h, "a", "severance s2e9 is missing", "g1", 1)
    assert "S02E09: it doesn't air until" in w.h.messages[0] and not w.arr.posted("EpisodeSearch")


async def test_unclear_reports_ask_back(world):
    w = await world("tv", tv(action="broken", episodes=[4]))
    w.arr.episode(1, 4, file=1).episode(2, 4, file=2)
    await w.mr.handle(w.h, "a", "severance episode 4 is broken", "g1", 1)
    assert w.h.reactions[-1] == NOT_FOUND and w.h.messages == ["Which season or episode of Severance (2022)?"]
    w.mr.llm = FakeLLM(ask("", "tv", action="missing"))
    await w.mr.handle(w.h, "a", "this ep is missing", "g1", 2)
    assert w.h.messages[-1].startswith("Which one do you mean?")
    w.mr.jev = None  # nothing vouches for it being about the server at all
    await w.mr.handle(w.h, "a", "my tv is broken lol", "g1", 3)
    assert len(w.h.messages) == 2


async def test_what_this_means_comes_from_the_chat(world):
    w = await world("tv", tv(action="missing", seasons=[2], episodes=[4]))
    w.arr.episode(2, 4)
    seen = []
    real = w.mr.llm.chat_messages

    async def spy(**kw):
        seen.append(kw["messages"][-1]["content"])
        return await real(**kw)
    w.mr.llm.chat_messages = spy
    await w.mr.handle(w.h, "a", "watching severance s2e4", "g1", 1)
    await w.mr.handle(w.h, "a", "this ep is missing", "g1", 2, "s2e4 of severance tonight")
    sent = json.loads(seen[-1])
    assert sent["message"] == "this ep is missing" and sent["replying_to"] == "s2e4 of severance tonight"
    assert sent["earlier_messages"][0] == {"from": "same person", "message": "watching severance s2e4"}


# ── downloaded, but not showing up ──────────────────────────────────────


async def test_missing_from_emby_only_rescans_until_it_shows(world, monkeypatch):
    monkeypatch.setattr(media_requests, "RESCAN_SETTLE_SECONDS", 0)
    w = await world("tv", tv(action="missing", seasons=[2], episodes=[4]), emby=EmbyServer(CATALOG))
    w.arr.episode(2, 4, file=24)
    await w.mr.handle(w.h, "a", "severance s2e4 isn't there", "g1", 1)
    assert w.emby.posts == ["Items/4/Refresh"] and w.arr.posted("RescanSeries")
    assert "Emby hadn't picked it up" in w.h.messages[0] and w.h.reactions == [WAITING]
    await w.mr.check_pending()
    assert w.h.reactions == [WAITING]
    w.emby.eps = [{"Id": "e", "Type": "Episode", "ParentIndexNumber": 2, "IndexNumber": 3, "IndexNumberEnd": 4}]
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE and not w.arr.posted("EpisodeSearch")


async def test_file_gone_from_disk_is_downloaded_again(world, monkeypatch):
    monkeypatch.setattr(media_requests, "RESCAN_SETTLE_SECONDS", 0)
    w = await world(reply=ask(action="missing"))
    await w.mr.handle(w.h, "a", "heat is missing", "g1", 1)
    assert w.arr.posted("RescanMovie") == [{"name": "RescanMovie", "movieId": 7}]
    w.arr.item.update(hasFile=False, movieFileId=0)  # the rescan noticed
    await w.mr.check_pending()
    await w.mr.check_pending()
    assert len(w.arr.posted("MoviesSearch")) == 1 and w.h.reactions == [WAITING]
    w.arr.item.update(hasFile=True, movieFileId=3)
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE


async def test_emby_being_down_is_not_blamed_on_radarr(world, monkeypatch):
    monkeypatch.setattr(media_requests, "RESCAN_SETTLE_SECONDS", 0)
    w = await world(reply=ask(action="missing"), emby=EmbyServer(CATALOG[1:]))
    w.store["media_alert_recipient"] = "+1678"
    await w.library.catalog()
    w.emby.down = True
    await w.mr.handle(w.h, "a", "heat is missing", "g1", 1)
    assert "told it to look again" not in w.h.messages[0] and "check the disk" in w.h.messages[0]
    await w.mr.check_pending()
    assert w.h.dms == [] and w.h.reactions == [WAITING]
    w.emby.down = False  # the rescan it couldn't ask for
    await w.mr.check_pending()
    await w.mr.check_pending()
    assert w.emby.posts == ["Library/Refresh"]
    w.emby.items = CATALOG
    await w.mr.check_pending()
    assert w.h.reactions[-1] == AVAILABLE


# ── Emby search ─────────────────────────────────────────────────────────


def names(found):
    return [i["title"] for i in found["items"]]


async def test_library_search(world):
    lib = (await world(emby=EmbyServer(CATALOG))).library
    exact = await lib.search({"title": "heat"})
    assert names(exact) == ["Heat"] and exact["items"][0]["year"] == 1995  # Fields were asked for
    assert exact["exact"]
    assert (await lib.search({"title": "Alien"}))["notes"] == ["Nothing on the server matched 'Alien'."]
    assert names(await lib.search({"title": "Paddingtn 2"})) == ["Paddington 2"]
    assert names(await lib.search({"genres": ["sci-fi"]})) == ["Severance"]
    assert names(await lib.search({"themes": ["heist"], "genres": ["Comedy"]}))[0] == "Heat"
    # A lone 10/10 vote doesn't outrank everything.
    assert names(await lib.search({"genres": ["Comedy"]})) == ["Paddington 2", "Heathers", "Home Video"]
    assert names(await lib.search({"person": "al pacino"})) == ["Heat"]
    assert names(await lib.search({"year_to": 1995, "min_rating": "8"})) == ["Heat"]
    # Junk from the model is ignored, not raised.
    assert len(names(await lib.search({"genres": 5, "year_from": "soon", "limit": "x", "type": []}))) == 5


async def test_library_like_and_newest(world):
    emby = EmbyServer(CATALOG, [{"Id": "e", "Type": "Episode", "SeriesId": "4", "DateCreated": iso(-1)}])
    lib = (await world(emby=emby)).library
    emby.similar = ["99", "2", "1"]  # 99 is a trailer or someone else's library
    assert names(await lib.search({"like": "Severance"})) == ["Paddington 2", "Heat"]
    emby.similar = []
    assert names(await lib.search({"like": "Severance"})) == ["Heat"]  # shares a genre
    unknown = await lib.search({"like": "Lost"})
    assert unknown["items"] == [] and "not on the server" in unknown["notes"][0]
    # The show is old; its newest episode isn't.
    assert names(await lib.search({"sort": "newest"}))[0] == "Severance"


async def test_catalog_is_cached_and_survives_an_outage(world):
    emby = EmbyServer(CATALOG)
    w = await world(emby=emby)
    await w.library.search({})
    emby.down = True
    assert names(await w.library.search({"title": "Heat"})) == ["Heat"]
    w.library._catalog = (w.library._catalog[0], -1e9, w.library._catalog[2])
    assert names(await w.library.search({"title": "Heat"})) == ["Heat"]


async def test_like_says_when_it_used_another_title(world):
    lib = (await world(emby=EmbyServer(CATALOG))).library
    assert "similar to 'Paddington 2'" in (await lib.search({"like": "Paddington"}))["notes"][0]
    # Heat isn't "Heat Wave": a part of the title is no seed.
    assert "itself is not on the server" in (await lib.search({"like": "Heat Wave"}))["notes"][0]


async def test_revoked_access_ends_at_once(world):
    w = await world(emby=EmbyServer(CATALOG))
    await w.library.search({})
    w.library._catalog = (w.library._catalog[0], float("-inf"), w.library._catalog[2])

    async def refused():
        await w.library._call("GET", "Users/Query", api_key="x")  # the fake's 401
    w.library._load = refused
    with pytest.raises(Exception, match="401"):
        await w.library.search({"title": "Heat"})
    assert w.library._catalog[2] == []


async def test_show_search_lists_its_seasons(world):
    eps = [{"Id": str(n), "Type": "Episode", "ParentIndexNumber": 1, "IndexNumber": n} for n in (1, 2)]
    lib = (await world(emby=EmbyServer(CATALOG, eps))).library
    found = await lib.search({"title": "severance"})
    assert found["items"][0]["episodes_by_season"] == {"1": 2} and "can't tell" in found["notes"][0]


def test_title_score_reads_sequels_and_accents():
    def hit(q, t, year=None): return title_score(q, {"title": t, "original": None, "year": year})
    for q, t in (("Rocky 2", "Rocky II"), ("Dune 2", "Dune: Part Two"), ("Pokemon", "Pokémon Detective Pikachu"),
                 ("Godfather Part 2", "The Godfather Part II"), ("Leon", "Léon: The Professional"),
                 ("Spiderman", "Spider-Man: Homecoming"), ("千と千尋の神隠し", "千と千尋の神隠し")):
        assert hit(q, t) >= 85, (q, t)
    assert hit("Dune 2021", "Dune", 2021) == 100
    for q, t in (("Dune: Part One", "Dune"), ("Star Wars: Episode V - The Empire Strikes Back",
                 "The Empire Strikes Back"), ("The Batman", "Batman")):
        assert 85 <= hit(q, t) < 100, (q, t)
    assert hit("Seven", "7") == 0 and hit("X", "10") == 0 and hit("Rocky", "Rocky II") < 100
    assert hit("Ran", "Rango") == 0 and hit("Two", "Two") == 100


def test_title_score_uses_whole_words():
    def row(t): return {"title": t, "original": None}
    assert title_score("Heat", row("Heathers")) == 0
    assert title_score("Dune", row("Dune: Part Two")) == 95
    assert title_score("Schitt’s Creek", row("Schitt's Creek")) == 100
    assert title_score("", row("Heat")) == 0


async def test_tool_is_only_offered_in_allowed_chats(world):
    w = await world(emby=EmbyServer(CATALOG))
    w.store["media_search_contexts"] = ["+1555", "default:dm"]

    def policy(kind, key): return SimpleNamespace(kind=kind, key=key)
    def offered(p): return bool(library_tool_schemas(w.library, p))
    assert offered(policy("group", "g1")) and offered(policy("dm", "+1555"))
    assert not offered(policy("group", "g2")) and not offered(None)
    assert not offered(policy("default", "default:dm"))
    ok = await dispatch_library_tool(w.library, {"title": "Heat"}, SimpleNamespace(policy=policy("group", "g1")))
    assert json.loads(ok)["items"][0]["title"] == "Heat"
    no = await dispatch_library_tool(w.library, {}, SimpleNamespace(policy=policy("group", "g2")))
    assert no.startswith("ERROR")
    w.store["emby_user_id"] = ""  # never falls back to an admin's view
    assert not offered(policy("group", "g1"))


async def test_question_is_answered_and_never_adds(world):
    reply = {**ask("Heat"), "search": {"title": "Heat"}}
    w = await world(reply=reply, intent="question", emby=EmbyServer(CATALOG))
    await w.mr.handle(w.h, "a", "is heat on there?", "g1", 1)
    assert w.h.messages == ["On the server: Heat (1995)"] and w.arr.calls == [] and w.h.reactions == []

    async def chat(**kw):
        if kw["purpose"] == "media_suggest":
            return {"content": chat.says}
        return {"content": json.dumps({"requests": [], "search": {"genres": ["Comedy"]}})}
    w.mr.llm.chat_messages = chat
    chat.says = "Paddington 2 (2017), easy."
    await w.mr.handle(w.h, "a", "something funny?", "g1", 2)
    assert w.h.messages[-1] == "Paddington 2 (2017), easy."
    chat.says = "NONE: nothing Korean on there, sorry"
    await w.mr.handle(w.h, "a", "korean comedies?", "g1", 4)
    assert w.h.messages[-1] == "nothing Korean on there, sorry"
    chat.says = "There are 3 of those."  # how many
    await w.mr.handle(w.h, "a", "how many comedies?", "g1", 5)
    assert w.h.messages[-1] == "There are 3 of those."
    chat.says = "Try Superbad!"  # not on the server
    await w.mr.handle(w.h, "a", "something funny?", "g1", 3)
    assert w.h.messages[-1].startswith("On the server: Paddington 2 (2017)")


async def test_several_titles_in_one_question(world):
    for shape in ({"title": ["Heat", "Alien"]}, [{"title": "Heat"}, {"title": "Alien"}]):
        w = await world(reply={"requests": [], "search": shape}, intent="question", emby=EmbyServer(CATALOG))
        await w.mr.handle(w.h, "a", "do we have heat and alien?", "g1", 1)
        assert w.h.messages == ["On the server: Heat (1995)\nAlien isn't on the server. Ask for it and I'll add it."]


async def test_question_about_another_title_than_the_request(world):
    w = await world(reply={**ask(action="broken"), "search": {"title": "Severance"}}, emby=EmbyServer(CATALOG))
    w.arr.found = [release("One", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "heat is corrupted. is severance on there?", "g1", 1)
    assert w.arr.grabs() == ["One"] and "Severance (2022)" in w.h.messages[-1]


async def test_open_question_and_ask_and_add(world):
    w = await world(reply={"requests": [], "search": {}}, intent="question", emby=EmbyServer(CATALOG))
    await w.mr.handle(w.h, "a", "what's on the server?", "g1", 1)
    assert w.h.messages[0].startswith("On the server: Severance (2022), Heat (1995)")
    # Asked for and answered as a request, so no second "it isn't there".
    w = await world(reply={**ask(action="broken"), "search": {"title": "Heat"}}, emby=EmbyServer([]))
    w.arr.found = [release("One", mappedMovieId=7)]
    await w.mr.handle(w.h, "a", "is heat on there? replace it if it's bad", "g1", 1)
    assert len(w.h.messages) == 1 and w.arr.grabs() == ["One"]


async def test_questions_are_ignored_without_emby(world):
    w = await world(reply=ask(), intent="question")
    await w.mr.handle(w.h, "a", "is heat on there?", "g1", 1)
    assert w.mr.llm.calls == 0 and w.h.messages == []


async def test_addressed_messages_are_claimed_only_when_clearly_requests(world):
    w = await world(emby=EmbyServer(CATALOG))
    async def claims(intent, bot_answers=True):
        w.mr.jev = FakeJev(**({"intent": intent} if intent else {}))
        return await w.mr.claims("get it in 4k", "g1", "a", "Heat has been here since...", bot_answers)
    assert await claims("request")
    assert not await claims(None) and not await claims("other") and not await claims("question")
    assert await claims("question", bot_answers=False)
    # What went to the bot instead is still what a later "it" points at.
    w.mr.heard("g1", "Yes, Heat is there")
    said = [m["message"] for m in w.mr._context("g1", "a", None)["earlier_messages"]]
    assert "get it in 4k" in said and said[-1] == "Yes, Heat is there"
    # JEV down: an answer to this module's own question is still its own.
    w.mr.heard("g1", "Which season or episode of Severance?")
    w.mr.jev = None
    assert await w.mr.claims("season 2", "g1", "a", "Which season or episode of Severance?", True)
    assert not await w.mr.claims("nice", "g1", "a", "Yes, Heat is there", True)


# ── admin page ──────────────────────────────────────────────────────────


def test_admin_media_page_round_trips_without_leaking_keys(tmp_path):
    from flask import Flask
    from werkzeug.datastructures import MultiDict
    from src.admin.blueprint import create_admin_blueprint
    from src.settings_store import SettingsStore
    from tests.test_admin_forms import _FormFields
    import threading

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    store = SettingsStore(str(tmp_path / "s.db"))
    seeded = {"emby_url": "http://emby:8096", "emby_api_key": "ekey-secret", "emby_user_id": "u1",
              "media_search_contexts": ["gone", "g1"], "media_versions_enabled": False,
              "media_version_any_quality": True}
    for k, v in seeded.items():
        store.set(k, v)

    class Contexts:
        async def list(self):
            return [SimpleNamespace(kind=k, key=key, label=key) for k, key in
                    (("default", "default:dm"), ("group", "g1"), ("dm", "+1555"))]

    class Library:
        async def users(self):
            return [{"id": "u1", "name": "bot", "admin": False}, {"id": "u2", "name": "root", "admin": True}]

    async def no_profiles(kind): return None
    media = SimpleNamespace(profiles=no_profiles, library=Library(), pending=[{
        "group_id": "g1", "items": [{"title": "Heat", "swap": {"eps": []}}]}])
    app = Flask(__name__)
    app.secret_key = "t"
    create_admin_blueprint(app=app, password_hash=b"x", settings_store=store, signal_handler=None,
                           loop=loop, admin_phone="+1", context_registry=Contexts(),
                           dispatcher=SimpleNamespace(media_requests=media))
    client = app.test_client()
    with client.session_transaction() as s:
        s["authenticated"] = True
    html = client.get("/admin/media").get_data(as_text=True)
    assert "ekey-secret" not in html and "default:dm" not in html
    assert "Heat (new copy)" in html and "root (admin: sees every library)" in html
    form = _FormFields()
    form.feed(html)
    assert "Saved." in client.post("/admin/media", data=MultiDict(form.pairs)).get_data(as_text=True)
    assert {k: store.get(k) for k in seeded} == seeded
    loop.call_soon_threadsafe(loop.stop)
