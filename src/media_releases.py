"""
Picking a replacement release for something already on the server, and
deciding when Radarr/Sonarr may be told to import one they'd refuse.

Pure functions over the v3 API's JSON; the calls live in media_requests.py.
The *arrs only expose message text for a rejection, so the prefixes below
are matched literally. Unrecognised wording always counts as a real
objection: the release is skipped, or the import is left for a human.
"""

import re
from typing import Optional

# Search-time objections that only say "you already have a file", which is
# the whole point of a replacement.
_HAVE_FILE = ("existing file", "season pack does not meet the upgrade criteria")
# ...or that some other copy is downloading. By the time releases are being
# picked, joining that download has already been ruled out.
_QUEUED = ("release in queue", "quality for release in queue")
_NOT_IN_PROFILE = "is not wanted in profile"
_NOT_PROFILE_LANGUAGE = " is wanted, but found "

# Import-time objections that only say "the old file scores higher".
_NOT_UPGRADE = (
    "not an upgrade for existing",
    "not a quality revision upgrade for existing",
    "not a custom format upgrade for existing",
)

RESOLUTIONS = (480, 576, 720, 1080, 2160)

# Words people use that don't appear literally in release names.
_ALIASES = {
    "dolby vision": r"(?:dv|dovi|dolby[\W_]*vision)",
    "dv": r"(?:dv|dovi|dolby[\W_]*vision)",
    "hdr": r"hdr(?:10)?\+?",
    "bluray": r"(?:blu[\W_]*ray|bdrip|brrip)",
    "blu-ray": r"(?:blu[\W_]*ray|bdrip|brrip)",
    "web": r"web(?:[\W_]*(?:dl|rip))?",
}


def norm(s: Optional[str]) -> str:
    return re.sub(r"[\W_]", "", (s or "").lower())


def _has(text: str, phrase: str) -> bool:
    """`phrase` as whole words in a release name, whatever the separators."""
    text = re.sub(r"['’]", "", text.lower())
    phrase = re.sub(r"['’]", "", phrase.lower()).strip()
    pattern = _ALIASES.get(phrase)
    if pattern is None:
        words = re.findall(r"[a-z0-9]+", phrase)
        if not words:
            return True
        pattern = r"[\W_]*".join(words)
    return re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text) is not None


def _edition_core(edition: str) -> str:
    # "the extended edition" / "Extended Cut" / "extended version" are one thing.
    core = re.sub(r"\b(the|cut|edition|version)\b", " ", edition, flags=re.I)
    return " ".join(core.split()) or edition


def clean_want(r: dict) -> dict:
    """The version asked for, from the LLM's extraction. Empty = any copy."""
    want = {}
    m = re.search(r"\d+", str(r.get("resolution") or ""))
    res = int(m.group(0)) if m else 0
    res = {4: 2160, 8: 0}.get(res, res)
    if res in RESOLUTIONS:
        want["resolution"] = res
    for key in ("edition", "language"):
        value = r.get(key)
        if isinstance(value, str) and norm(value):
            want[key] = value.strip()[:40]
    prefer = r.get("prefer")
    if isinstance(prefer, list):
        prefer = [str(p).strip()[:40] for p in prefer if isinstance(p, str) and norm(p)][:5]
        if prefer:
            want["prefer"] = prefer
    return want


def describe_want(want: dict) -> str:
    """'a 4K director's cut copy' for replies; 'another copy' with no wants."""
    res = want.get("resolution")
    parts = ["4K" if res == 2160 else f"{res}p" if res else "", want.get("language") or "",
             *(want.get("prefer") or []), want.get("edition") or ""]
    text = " ".join(p for p in parts if p)
    if not text:
        return "another copy"
    # By sound: "an HDR copy", "an x265 copy", but "a UHD copy".
    an = re.match(r"[aeio]|un(?=cut|rated)|hdr|hevc|hlg|x26", text, re.I)
    return f"{'an' if an else 'a'} {text} copy"


def quality_of(x: dict) -> dict:
    return (x.get("quality") or {}).get("quality") or {}


def describe(x: dict) -> str:
    """'Bluray-2160p, 54.1 GB' for a release or a file."""
    name = quality_of(x).get("name") or "unknown quality"
    size = x.get("size") or 0
    return f"{name}, {size / 1e9:.1f} GB" if size else name


def _names(x: dict) -> str:
    return " ".join(str(x.get(k) or "") for k in ("title", "edition", "sceneName", "relativePath"))


def _speaks(x: dict, language: str) -> bool:
    names = {norm(lang.get("name")) for lang in x.get("languages") or []}
    return norm(language) in names


def file_meets(file: dict, want: dict) -> bool:
    """Whether the file already on the server is what was asked for."""
    if want.get("resolution") and quality_of(file).get("resolution") != want["resolution"]:
        return False
    if want.get("edition") and not _has(_names(file), _edition_core(want["edition"])):
        return False
    if want.get("language") and not _speaks(file, want["language"]):
        return False
    media = file.get("mediaInfo") or {}
    text = " ".join([_names(file), quality_of(file).get("name") or "",
                     str(media.get("videoDynamicRangeType") or ""),
                     str(media.get("audioCodec") or "")])
    return all(_has(text, p) for p in want.get("prefer") or [])


def choose(releases: list[dict], *, want: dict, current: dict, avoid: set[str],
           broken: bool, any_quality: bool) -> list[dict]:
    """Releases worth grabbing, best first.

    `releases` is already in Radarr/Sonarr's own preference order, which
    stands except where the request says otherwise. `avoid` holds norm()ed
    titles of releases already tried, so reporting a bad copy twice moves
    on instead of fetching the same one again. A quality outside the
    profile is only allowed when the person named that resolution.

    `prefer` words only rank a first copy, but a file that plays isn't
    replaced by one that has none of them."""
    have = quality_of(current).get("resolution") or 0

    def preferred(r: dict) -> int:
        text = f"{_names(r)} {quality_of(r).get('name') or ''}"
        return sum(_has(text, p) for p in want.get("prefer") or [])

    def ok(r: dict) -> bool:
        if not r.get("downloadAllowed") or norm(r.get("title")) in avoid:
            return False
        for why in r.get("rejections") or []:
            low = str(why).lower()
            if low.startswith(_HAVE_FILE + _QUEUED):
                continue
            if _NOT_PROFILE_LANGUAGE in low and want.get("language"):
                continue  # the profile's language; the one asked for is checked below
            if _NOT_IN_PROFILE in low and any_quality and want.get("resolution"):
                continue
            return False
        res = quality_of(r).get("resolution") or 0
        if want.get("resolution") and res != want["resolution"]:
            return False
        if want.get("edition") and not _has(_names(r), _edition_core(want["edition"])):
            return False
        if want.get("language") and not _speaks(r, want["language"]):
            return False
        if want.get("prefer") and current and not broken and not preferred(r):
            return False
        # "A better copy" or "in HDR" must not be a downgrade. A lower-quality
        # file that plays does beat a corrupt one.
        return broken or res >= have or any(want.get(k) for k in ("resolution", "edition", "language"))

    group = norm(current.get("releaseGroup"))

    def rank(r: dict) -> tuple:
        res = quality_of(r).get("resolution") or 0
        return (
            not want.get("resolution") and res < have,
            -preferred(r),
            # The same group's other upload is likely the same bad encode.
            broken and bool(group) and norm(r.get("releaseGroup")) == group,
        )

    return sorted(filter(ok, releases), key=rank)


def import_objections(candidate: dict) -> tuple[bool, list[str]]:
    """(forceable, reasons) for one GET /manualimport item. Forceable only
    when every objection is "not an upgrade": a forced import skips the
    sample, audio and wrong-episode checks too, so nothing else may be
    pending. No objections at all isn't forceable either; that's a file
    Radarr/Sonarr will import by itself, or one it failed to read."""
    reasons = [str(r.get("reason") if isinstance(r, dict) else r)
               for r in candidate.get("rejections") or []]
    return (
        bool(reasons) and bool(candidate.get("quality"))
        and all(r.lower().startswith(_NOT_UPGRADE) for r in reasons),
        reasons,
    )
