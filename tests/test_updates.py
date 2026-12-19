import io
import json

import pytest

from stonemaker import updates


@pytest.mark.parametrize("tag,current,want", [
    ("v0.3.1", "0.3.0", True), ("v0.4.0", "0.3.9", True), ("v1.0", "0.9.9", True), ("v0.10.0", "0.9.0", True),
    ("v0.3.0", "0.3.0", False), ("0.3.0", "0.3.0", False), ("v0.2.9", "0.3.0", False), ("v0.3", "0.3.0", False),
    ("v0.3.1-beta", "0.3.0", True), ("nightly", "0.3.0", False), ("", "0.3.0", False),
])
def test_newer(tag, current, want):
    assert updates.newer(tag, current) is want


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_latest_reads_the_release():
    body = {"tag_name": "v0.4.0", "name": "StoneMaker 0.4.0", "html_url": "https://example/rel", "draft": False,
            "prerelease": False}
    got = updates.latest(opener=lambda url: _Resp(json.dumps(body).encode()))
    assert got == {"tag": "v0.4.0", "name": "StoneMaker 0.4.0", "url": "https://example/rel"}
    with pytest.raises(ValueError):
        updates.latest(opener=lambda url: _Resp(json.dumps(dict(body, prerelease=True)).encode()))
