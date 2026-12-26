"""Anonymous, bounded public data reads for automatic research turns."""

import asyncio
import codecs
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network
import re
import socket

import aiohttp
from pydantic import Field
from yarl import URL

from . import library
from .manifest import Record

MAX_SOURCES = 4
_MAX_BYTES = 32 * 1024
_MAX_URL = 2048


class Closed(ValueError):
    """An address this desk does not read, with the reason the worker is told."""


class Source(Record):
    url: str = Field(max_length=_MAX_URL)
    retrieved_at: str
    text: str = Field(max_length=_MAX_BYTES)
    truncated: bool
    error: str


def _public_socket(info):
    # Check the numeric destination actually being connected to, including every
    # DNS retry. A separate hostname preflight would allow a second resolution.
    family, kind, proto, _, address = info
    ip = ip_address(address[0])
    if (address[1] != 443 or not ip.is_global or ip.is_multicast or ip.is_reserved
            or (ip.version == 6 and (ip not in ip_network("2000::/3") or ip.sixtofour or ip.teredo))):
        raise OSError("Public HTTPS destinations only")
    return socket.socket(family, kind, proto)


def _public_url(value):
    url = URL(value).with_fragment(None)
    if (url.scheme != "https" or not url.raw_host or url.port != 443
            or url.raw_user is not None or url.raw_password is not None
            or len(str(url)) > _MAX_URL or "%" in url.raw_host
            or any(re.search(r"token|password|signature|secret|api[-_]?key|^(key|auth|sig)$", key, re.I)
                   for key in url.query)):
        raise ValueError("Expected a public HTTPS URL without credentials")
    if library.paper_url(url.raw_host.lower(), url.raw_path_qs) and library.lenses():
        raise Closed(library.NO_PAPERS)
    return url


async def _read(session, value):
    url = None
    stamp = datetime.now(timezone.utc).isoformat()
    try:
        async with asyncio.timeout(15):
            url = _public_url(value)
            for _ in range(4):
                async with session.get(url, allow_redirects=False) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        url = _public_url(url.join(URL(response.headers["Location"])))
                        continue
                    if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Expected uncompressed data")
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(8192):
                        data.extend(chunk)
                        if len(data) > _MAX_BYTES:
                            break
                    truncated = len(data) > _MAX_BYTES
                    text = codecs.getincrementaldecoder("utf-8-sig")().decode(data[:_MAX_BYTES], final=not truncated)
                    if not text.strip() or "\0" in text:
                        raise ValueError("Expected UTF-8 text")
                    return Source(url=str(url), retrieved_at=stamp, text=text, truncated=truncated, error="")
    except Closed as error:
        return Source(url=value[:_MAX_URL], retrieved_at=stamp, text="", truncated=False, error=str(error))
    except (aiohttp.ClientError, OSError, ValueError, KeyError):
        pass
    return Source(url=str(url) if url else "", retrieved_at=stamp, text="", truncated=False,
                  error="Could not read public UTF-8 data. Try another public HTTPS source.")


async def _fetch(urls):
    connector = aiohttp.TCPConnector(socket_factory=_public_socket)
    async with aiohttp.ClientSession(connector=connector, cookie_jar=aiohttp.DummyCookieJar(),
                                     trust_env=False, auto_decompress=False,
                                     headers={"Accept-Encoding": "identity", "User-Agent": "Milfoil/1"}) as session:
        return await asyncio.gather(*(_read(session, url) for url in urls))


def fetch(urls):
    """Read public data and library passages, in the order asked."""
    public = [url for url in urls if not url.startswith(library.PREFIX)]
    read = iter(asyncio.run(_fetch(public)) if public else ())
    return [Source.model_validate(library.read(url)).model_dump() if url.startswith(library.PREFIX)
            else next(read).model_dump() for url in urls]
