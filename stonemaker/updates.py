"""Is there a newer StoneMaker? Asks GitHub for the latest release (no account, nothing about the user is sent)."""
import json
import re
import urllib.request

from . import __version__

LATEST = "https://api.github.com/repos/JonNexus7/StoneMaker/releases/latest"


def version_tuple(v):
    """'v0.3.0' -> (0, 3, 0). Anything after the numbers (a '-beta' or a build note) is ignored."""
    m = re.match(r"\s*v?(\d+(?:\.\d+)*)", str(v or ""))
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def newer(tag, current=__version__):
    """True if release tag `tag` is a later version than `current`."""
    a, b = version_tuple(tag), version_tuple(current)
    if not a or not b:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def latest(opener=None, timeout=10):
    """{'tag', 'name', 'url'} of the latest published release."""
    # (bandit B310: fixed https addresses only)
    opener = opener or (lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={  # nosec B310
        "User-Agent": "StoneMaker/%s (+https://github.com/JonNexus7/StoneMaker)" % __version__,
        "Accept": "application/vnd.github+json"}), timeout=timeout))
    with opener(LATEST) as r:
        d = json.loads(r.read().decode("utf-8"))
    if d.get("draft") or d.get("prerelease") or not d.get("tag_name"):
        raise ValueError("no published release")
    return {"tag": d["tag_name"], "name": d.get("name") or d["tag_name"], "url": d.get("html_url")}
