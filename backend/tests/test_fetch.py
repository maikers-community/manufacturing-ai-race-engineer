import httpx
import pytest

from app.data.catalog import DATASETS
from app.data.fetch import fetch_dataset

DS = DATASETS["wec-2024-le-mans-race"]


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_downloads_all_files(tmp_path):
    seen = []

    def handler(request: httpx.Request):
        seen.append(str(request.url))
        return httpx.Response(200, content=b"\xef\xbb\xbfA,B\n1,2\n")

    paths = fetch_dataset(DS, tmp_path, client=_client(handler))
    assert len(paths) == 3 and all(p.exists() for p in paths)
    assert all(u.startswith("https://raw.githubusercontent.com/tobi/imsa_data/") for u in seen)
    assert DS.is_downloaded(tmp_path)


def test_fetch_skips_existing_unless_forced(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, content=b"x,y\n")

    fetch_dataset(DS, tmp_path, client=_client(handler))
    fetch_dataset(DS, tmp_path, client=_client(handler))
    assert calls["n"] == 3
    fetch_dataset(DS, tmp_path, force=True, client=_client(handler))
    assert calls["n"] == 6


def test_fetch_rejects_empty_and_http_errors(tmp_path):
    with pytest.raises(RuntimeError):
        fetch_dataset(
            DS, tmp_path, client=_client(lambda r: httpx.Response(200, content=b"\xef\xbb\xbf "))
        )
    with pytest.raises(httpx.HTTPStatusError):
        fetch_dataset(DS, tmp_path / "b", client=_client(lambda r: httpx.Response(404)))
    # nothing half-written
    assert not DS.is_downloaded(tmp_path)
