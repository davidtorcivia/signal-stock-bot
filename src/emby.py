"""
Read-only view of the Emby catalog: "is Heat on there?", "any good heist
movies?", "something like Severance", "what's new?".

Used by the media request chats directly and by the bots through the
`media_library_search` tool, which only exists in chats the admin allows.

The whole catalog (small rows, no artwork or cast) is pulled once and
matched locally. Emby's own SearchTerm ORs its words, has no typo tolerance
and ranks tags and people alongside titles, so its top hit is no proof that
a title is there.

Everything is read as one Emby user picked on admin → Media. An API key on
its own sees every library with no parental limits, so with no user picked
the catalog stays closed instead of defaulting to an admin's view.
"""

import asyncio
import json
import logging
import random
import re
import time
import unicodedata
from datetime import datetime
from typing import Optional

import aiohttp
from thefuzz import fuzz

logger = logging.getLogger(__name__)

CATALOG_TTL_SECONDS = 1800
PAGE = 1000
MAX_RESULTS = 15  # keeps a tool result under the 6000-char envelope
TYPES = {"Movie": "movie", "Series": "tv"}
FIELDS = ("ProductionYear,Genres,CommunityRating,OfficialRating,Overview,"
          "RunTimeTicks,DateCreated,ProviderIds,Tags,OriginalTitle")

LIBRARY_TOOL_NAME = "media_library_search"
LIBRARY_TOOL = {
    "type": "function",
    "function": {
        "name": LIBRARY_TOOL_NAME,
        "description": (
            "Search the group's own media server (Emby) for movies and TV "
            "shows people here can watch right now. Use it whenever someone "
            "asks what to watch, whether a title is on the server, for "
            "something similar to a title, or what was added recently. Only "
            "name titles it returns as being on the server. Combine filters "
            "freely; all are optional."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": (
                    "Check whether this title is on the server. Use its full official "
                    "name: \"Dune: Part Two\", not \"Dune 2\". Shows come back with the "
                    "episodes there per season; picture quality isn't known.")},
                "like": {"type": "string", "description": "Find titles similar to this one."},
                "person": {"type": "string", "description": "Actor or director."},
                "genres": {"type": "array", "items": {"type": "string"},
                           "description": "e.g. Comedy, Thriller, Science Fiction."},
                "themes": {"type": "array", "items": {"type": "string"},
                           "description": (
                               "Words to look for in plot summaries and tags. Give synonyms, "
                               "e.g. [\"heist\", \"robbery\", \"con artist\"].")},
                "type": {"type": "string", "enum": ["movie", "tv"]},
                "year_from": {"type": "integer"},
                "year_to": {"type": "integer"},
                "min_rating": {"type": "number", "description": "0-10 community rating."},
                "max_minutes": {"type": "integer", "description": "Longest runtime."},
                "sort": {"type": "string", "enum": ["best", "newest", "random"],
                         "description": "newest = most recently added to the server."},
                "limit": {"type": "integer", "description": f"1-{MAX_RESULTS}, default 10."},
            },
            "required": [],
        },
    },
}


def _fold(s: Optional[str]) -> str:
    """Lowercase, without accents or a trailing "(1995)"."""
    s = unicodedata.normalize("NFKD", re.sub(r"\s*\(\d{4}\)\s*$", "", s or ""))
    return "".join(c for c in s if not unicodedata.combining(c)).casefold().replace("&", " and ")


def _norm(s: Optional[str]) -> str:
    return re.sub(r"[\W_]", "", _fold(s))


def _genre(s: str) -> str:
    return _norm(s).replace("sciencefiction", "scifi")


def _num(value, kind=float):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def _strings(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [v for v in value or [] if isinstance(v, str) and v.strip()] if isinstance(value, list) else []


def _when(iso: Optional[str]) -> float:
    # Emby writes 7 fractional digits, one more than fromisoformat takes on 3.10.
    m = re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", iso or "")
    return datetime.fromisoformat(m.group(0) + "+00:00").timestamp() if m else 0.0


_ARTICLES = ("the", "a", "an")
_NUMERALS = {w: str(n) for n, words in enumerate((
    "two ii", "three iii", "four iv", "five v", "six vi", "seven vii", "eight viii",
    "nine ix", "ten x"), start=2) for w in words.split()}


def _words(s: Optional[str]) -> list[str]:
    """Title words, with sequels spelled one way: "The Godfather Part II",
    "Godfather 2" and "Godfather: Part Two" are all [godfather, 2]."""
    words = re.findall(r"[^\W_]+", re.sub(r"['’]", "", _fold(s)))
    if len(words) > 1 and words[0] in _ARTICLES:
        words = words[1:]
    out: list[str] = []
    for i, w in enumerate(words):
        # Not the first word: "Seven" and "X" are titles.
        if i and w in _NUMERALS and (len(w) < 3 or w[0] in "iv" or out[-1] == "part"):
            w = _NUMERALS[w]
        if w.isdigit() and len(out) > 1 and out[-1] == "part":
            out.pop()
        out.append(w)
    return out


def _led(s: Optional[str]) -> bool:
    words = _fold(s).split()
    return len(words) > 1 and words[0] in _ARTICLES


def title_score(query: str, row: dict) -> int:
    """0-100. Exact beats leading words beats a typo; below 85 is no match.
    Whole words only, so "Heat" doesn't find Heathers. 96 is exact but for
    a leading article: "Batman" may or may not mean The Batman."""
    q, best = _words(query), 0
    if len(q) > 1 and q[-1] == str(row.get("year")):
        q = q[:-1]  # "Dune 2021"
    joined = "".join(q)
    for name in (row["title"], row.get("original")):
        n = _words(name)
        if not q or not n:
            continue
        if "".join(n) == joined:
            if _led(query) == _led(name):
                return 100
            best = max(best, 96)
            continue
        # Joined, so "Spiderman" finds "Spider-Man: Homecoming".
        if any("".join(n[:k]) == joined for k in range(1, len(n))):
            best = max(best, 95)
        elif any(n[i:i + len(q)] == q for i in range(1, len(n))):
            best = max(best, 88)
        else:
            score = fuzz.ratio(joined, "".join(n)) if len(joined) >= 5 else 0
            if len(n) < len(q) and (q[:len(n)] == n or (len(n) > 1 and q[-len(n):] == n)):
                score = max(score, 86)  # "Dune: Part One" for Dune
            best = max(best, min(score, 94) if score >= 85 else 0)
    return best


class EmbyLibrary:
    def __init__(self, settings_store):
        self.store = settings_store
        self._session: Optional[aiohttp.ClientSession] = None
        self._lock = asyncio.Lock()
        self._catalog: tuple[tuple, float, list[dict]] = ((), 0.0, [])

    # ── access ──────────────────────────────────────────────────────────

    def _config(self) -> tuple[str, str, str]:
        url, key, user = (
            str(self.store.get(k, "") or "").strip()
            for k in ("emby_url", "emby_api_key", "emby_user_id")
        )
        # Reverse-proxy setups often only pass /emby through; the direct port takes both.
        url = re.sub(r"/emby$", "", url.rstrip("/"), flags=re.I)
        return url, key, user

    def ready(self) -> bool:
        return all(self._config())

    def allows(self, policy) -> bool:
        """Whether this chat may see the catalog. Fails closed: the shared
        default rows would open it to every unregistered DM."""
        if policy is None or getattr(policy, "kind", None) not in ("group", "dm"):
            return False
        allowed = set(_strings(self.store.get("media_search_contexts")))
        if self.store.get("media_requests_enabled"):
            allowed |= set(_strings(self.store.get("media_request_groups")))
        return self.ready() and getattr(policy, "key", None) in allowed

    async def _call(self, method: str, path: str, **params):
        url, key, _ = self._config()
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        # Header, not ?api_key=: aiohttp puts the URL in its error messages.
        async with self._session.request(
            method, f"{url}/emby/{path}", params=params, headers={"X-Emby-Token": key},
        ) as resp:
            resp.raise_for_status()
            return await resp.json() if method == "GET" else None

    async def users(self) -> Optional[list[dict]]:
        """[{id, name, admin}] for the admin page, doubling as its connection
        test. None until a URL and key are saved."""
        if not all(self._config()[:2]):
            return None
        found = await self._call("GET", "Users/Query")
        return [{"id": u["Id"], "name": u.get("Name") or u["Id"],
                 "admin": bool((u.get("Policy") or {}).get("IsAdministrator"))}
                for u in found.get("Items") or []]

    async def _items(self, **params) -> list[dict]:
        found = await self._call(
            "GET", f"Users/{self._config()[2]}/Items", Recursive="true",
            EnableImages="false", EnableUserData="false", **params)
        # Older servers list episodes that haven't aired as virtual items.
        return [i for i in found.get("Items") or [] if i.get("LocationType") != "Virtual"]

    # ── catalog ─────────────────────────────────────────────────────────

    async def catalog(self, fresh: bool = False) -> list[dict]:
        """`fresh` reads Emby now, and raises rather than answer from the
        last copy when it can't."""
        async with self._lock:
            config = self._config()
            cached_for, at, rows = self._catalog
            if (not fresh and cached_for == config
                    and time.monotonic() - at < CATALOG_TTL_SECONDS):
                return rows
            try:
                rows = await self._load()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if isinstance(e, aiohttp.ClientResponseError) and e.status < 500:
                    # Key revoked or user removed: that's access withdrawn,
                    # not an outage to paper over.
                    self._catalog = ((), 0.0, [])
                    raise
                if not fresh and cached_for == config and rows:
                    logger.warning("Emby unreachable; answering from the last catalog")
                    return rows
                raise
            self._catalog = (config, time.monotonic(), rows)
            return rows

    async def _load(self) -> list[dict]:
        rows, seen, start = [], set(), 0
        while True:
            page = await self._items(
                IncludeItemTypes=",".join(TYPES), Fields=FIELDS, SortBy="SortName",
                GroupItemsIntoCollections="false", StartIndex=start, Limit=PAGE)
            for i in page:
                if i.get("Type") not in TYPES or not i.get("Name"):
                    continue
                ids = {k.lower(): str(v) for k, v in (i.get("ProviderIds") or {}).items() if v}
                kind = TYPES[i["Type"]]
                main_id = ids.get("tmdb" if kind == "movie" else "tvdb")
                # The same title in two libraries is one title to a viewer.
                key = (kind, main_id or (_norm(i["Name"]), i.get("ProductionYear")))
                if key in seen:
                    continue
                seen.add(key)
                tags = [t for t in i.get("Tags") or [] if isinstance(t, str)]
                tags += [t.get("Name") or "" for t in i.get("TagItems") or []]
                genres = i.get("Genres") or []
                rows.append({
                    "id": i["Id"], "title": i["Name"], "original": i.get("OriginalTitle"),
                    "type": kind, "year": i.get("ProductionYear"), "genres": genres,
                    "rating": i.get("CommunityRating"), "certificate": i.get("OfficialRating"),
                    "minutes": round((i.get("RunTimeTicks") or 0) / 6e8) or None,
                    "overview": i.get("Overview") or "", "added": _when(i.get("DateCreated")),
                    "ids": ids,
                    "text": " ".join([i["Name"], i.get("Overview") or "", *genres, *tags]).lower(),
                })
            start += PAGE
            if len(page) < PAGE:
                logger.info(f"Emby catalog loaded: {len(rows)} titles")
                return rows

    async def _similar(self, seed: dict, rows: list[dict]) -> list[dict]:
        found = await self._call("GET", f"Items/{seed['id']}/Similar",
                                 UserId=self._config()[2], Limit=50)
        order = {i["Id"]: n for n, i in enumerate(found.get("Items") or [])}
        hits = sorted((r for r in rows if r["id"] in order), key=lambda r: order[r["id"]])
        if hits:
            return hits
        genres = {_genre(g) for g in seed["genres"]}
        shared = [(len(genres & {_genre(g) for g in r["genres"]}), r) for r in rows if r is not seed]
        return [r for n, r in sorted(shared, key=lambda x: -x[0]) if n]

    async def _person_ids(self, name: str) -> Optional[set[str]]:
        people = await self._items(IncludeItemTypes="Person", SearchTerm=name, Limit=20)
        best = max(people, key=lambda p: fuzz.ratio(_norm(name), _norm(p.get("Name"))), default=None)
        if best is None or fuzz.ratio(_norm(name), _norm(best.get("Name"))) < 85:
            return None
        return {i["Id"] for i in await self._items(
            IncludeItemTypes=",".join(TYPES), PersonIds=best["Id"], Limit=500)}

    async def _new_episode_dates(self) -> dict[str, float]:
        """Series id → when its latest episode was added. A series' own date
        is when the show first appeared, which hides new seasons."""
        dates: dict[str, float] = {}
        for e in await self._items(IncludeItemTypes="Episode", Fields="DateCreated",
                                   SortBy="DateCreated", SortOrder="Descending", Limit=300):
            if e.get("SeriesId"):
                dates.setdefault(e["SeriesId"], _when(e.get("DateCreated")))
        return dates

    async def _episodes(self, series_id: str) -> set[tuple]:
        """(season, episode) for everything Emby lists of a show."""
        listed = set()
        for e in await self._items(ParentId=series_id, IncludeItemTypes="Episode"):
            first = e.get("IndexNumber")
            if first is not None:  # a two-part file is one item, 1 to 2
                for n in range(first, (e.get("IndexNumberEnd") or first) + 1):
                    listed.add((e.get("ParentIndexNumber"), n))
        return listed

    async def _season_counts(self, series_id: str) -> dict[str, int]:
        try:
            seasons = [s for s, _ in await self._episodes(series_id) if s]
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.warning(f"Emby episode list failed: {type(e).__name__}: {e}")
            return {}
        return {str(n): seasons.count(n) for n in sorted(set(seasons))}

    async def search(self, args: dict, limit: Optional[int] = None) -> dict:
        """{matching, items, notes}. Arguments come from an LLM, so junk
        values are ignored rather than raised."""
        rows, notes = await self.catalog(), []
        if args.get("type") in ("movie", "tv"):
            rows = [r for r in rows if r["type"] == args["type"]]
        lo, hi = _num(args.get("year_from"), int), _num(args.get("year_to"), int)
        rows = [r for r in rows if (not lo or (r["year"] or 0) >= lo)
                and (not hi or 0 < (r["year"] or 0) <= hi)]

        title = args.get("title")
        if isinstance(title, str) and title.strip():
            scored = sorted(((title_score(title, r), r) for r in rows), key=lambda x: -x[0])
            rows = [r for score, r in scored if score >= 85]
            if not rows:
                notes.append(f"Nothing on the server matched '{title}'.")
            elif scored[0][0] < 100:
                notes.append(f"Nothing is called exactly '{title}'; these are the closest.")
            if rows:
                notes.append("Picture quality and version aren't known here. If asked, say you can't tell.")
            found = self._result(rows, args, limit, notes)
            found["exact"] = bool(rows) and scored[0][0] == 100
            for r, item in list(zip(rows, found["items"]))[:3]:
                if r["type"] == "tv":
                    item["episodes_by_season"] = await self._season_counts(r["id"])
            return found

        ordered = False
        like = args.get("like")
        if isinstance(like, str) and like.strip():
            everything = await self.catalog()  # the seed may be the other type
            seed = max(everything, key=lambda r: title_score(like, r), default=None)
            score = title_score(like, seed) if seed is not None else 0
            if score >= 87:  # not a mere part of the title asked about
                rows, ordered = await self._similar(seed, rows), True
                if score < 96:
                    notes.append(f"Nothing is called exactly '{like}'; these are similar to "
                                 f"'{seed['title']}' ({seed['year']}). If that isn't the one meant, say so.")
            else:
                notes.append(f"'{like}' itself is not on the server, so similar titles can't be "
                             "looked up directly; use genres and themes instead.")
                if not (_strings(args.get("genres")) or _strings(args.get("themes"))):
                    rows = []
        person = args.get("person")
        if isinstance(person, str) and person.strip():
            ids = await self._person_ids(person)
            rows = [r for r in rows if r["id"] in (ids or ())]
            if not rows:
                notes.append(f"Nothing with {person} on the server.")
        floor, longest = _num(args.get("min_rating")), _num(args.get("max_minutes"), int)
        if floor:
            rows = [r for r in rows if (r["rating"] or 0) >= floor]
        if longest:
            rows = [r for r in rows if r["minutes"] and r["minutes"] <= longest]

        genres = [_genre(g) for g in _strings(args.get("genres")) if _genre(g)]
        themes = [re.compile(rf"\b{re.escape(t.strip().lower())}") for t in _strings(args.get("themes"))]
        hits: dict[str, int] = {}
        if genres or themes:
            for r in rows:
                have = [_genre(g) for g in r["genres"]]
                hits[r["id"]] = (sum(any(g in h for h in have) for g in genres)
                                 + 2 * sum(bool(t.search(r["text"])) for t in themes))
            if ordered:  # already similar: Emby's order stands, best fits first
                rows = sorted(rows, key=lambda r: not hits[r["id"]])
                hits = {}
            else:
                rows = [r for r in rows if hits[r["id"]]]

        sort = args.get("sort")
        if sort == "newest":
            fresh = await self._new_episode_dates() if args.get("type") != "movie" else {}
            rows = sorted(rows, key=lambda r: -max(r["added"], fresh.get(r["id"], 0)))
        elif sort == "random":
            rows = random.sample(rows, len(rows))
        elif not ordered:
            # A 9.6+ average is one or two votes on something obscure.
            rows = sorted(rows, key=lambda r: -(r["rating"] or 0) if (r["rating"] or 0) <= 9.5 else 0)
        if hits and sort != "newest":
            rows = sorted(rows, key=lambda r: -hits[r["id"]])
        return self._result(rows, args, limit, notes)

    @staticmethod
    def _result(rows: list[dict], args: dict, limit: Optional[int], notes: list[str]) -> dict:
        if limit is None:
            limit = max(1, min(MAX_RESULTS, _num(args.get("limit"), int) or 10))
        items = [{
            k: v for k, v in {
                "title": r["title"], "year": r["year"], "type": r["type"],
                "genres": r["genres"][:3], "rating": r["rating"] and round(r["rating"], 1),
                "certificate": r["certificate"], "minutes": r["minutes"],
                "about": r["overview"][:140],
            }.items() if v
        } for r in rows[:limit]]
        out = {"matching": len(rows), "items": items}
        if notes:
            out["notes"] = notes
        return out

    # ── "it's downloaded but I can't see it" ────────────────────────────

    def _find(self, rows: list[dict], kind: str, record: dict) -> Optional[dict]:
        """A Radarr/Sonarr record's entry, by id and then by title and year."""
        key = "tmdb" if kind == "movie" else "tvdb"
        want = str(record.get(f"{key}Id") or "")
        rows = [r for r in rows if r["type"] == kind]
        return next((r for r in rows if want and r["ids"].get(key) == want), None) or next(
            (r for r in rows if not r["ids"].get(key) and r["year"] == record.get("year")
             and _norm(r["title"]) == _norm(record.get("title"))), None)

    async def shows(self, kind: str, record: dict, episodes: list[dict]) -> bool:
        """Whether Emby lists this movie, or every one of these episodes.
        Asks Emby now, and raises if it can't."""
        entry = self._find(await self.catalog(fresh=True), kind, record)
        if entry is None or kind == "movie":
            return entry is not None
        listed = await self._episodes(entry["id"])
        return all((e["seasonNumber"], e["episodeNumber"]) in listed for e in episodes)

    async def rescan(self, kind: str, record: dict) -> None:
        """Look for new files: just the show if Emby knows it, else everything."""
        entry = self._find(await self.catalog(), kind, record)
        if entry is not None:
            await self._call("POST", f"Items/{entry['id']}/Refresh", Recursive="true")
        else:
            await self._call("POST", "Library/Refresh")


# ── bot tool, shared by the writer, deep_think and tool_bot loops ───────


def library_tool_schemas(library, policy) -> list[dict]:
    """Depends only on settings and policy, never on whether Emby is up, so
    an outage can't rewrite the cached prompt prefix."""
    return [LIBRARY_TOOL] if library is not None and library.allows(policy) else []


async def dispatch_library_tool(library, args: dict, caller_ctx) -> str:
    # Checked again here: the allow-list can change while a turn is running.
    if library is None or not library.allows(getattr(caller_ctx, "policy", None)):
        return "ERROR: the media library isn't available in this chat."
    try:
        found = await library.search(args if isinstance(args, dict) else {})
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        logger.warning(f"Emby search failed: {type(e).__name__}: {e}")
        return "ERROR: the media server didn't answer. Say so; don't guess what's on it."
    return json.dumps(found, ensure_ascii=False)
