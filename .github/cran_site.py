"""Decide which tagged documentation, if any, is ready for the stable site."""

import gzip
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen


VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"


def read_url(url):
    req = Request(url, headers={"User-Agent": "pkgdown-cran-check", "Cache-Control": "no-cache"})
    with urlopen(req, timeout=45) as response:
        return response.read()


def cran_version(package, index):
    records = re.findall(rf"^Package: {re.escape(package)}\r?\nVersion: ([^\s]+)", index, re.M)
    if not records:
        if not re.search(r"^Package: [^\s]+\r?\nVersion: ", index, re.M):
            raise ValueError("Invalid CRAN source index")
        return None
    if len(records) != 1 or not re.fullmatch(VERSION, records[0]):
        raise ValueError(f"Unexpected CRAN versions for {package}: {records}")
    return records[0]


def needs_update(version, homepage):
    badge = re.search(rf'<small[^>]*class="nav-text[^>]*>({VERSION})</small>', homepage)
    if not badge:
        raise ValueError("Cannot verify the stable navbar version")
    live = badge[1]
    if tuple(map(int, live.split("."))) > tuple(map(int, version.split("."))):
        raise ValueError(f"Refusing to roll back {live} to {version}")
    return live != version


def verify_release(package, version, release, pin):
    tag = f"v{version}"
    if release["tag_name"] != tag or release["draft"] or release["prerelease"]:
        raise ValueError(f"Expected a published release for {tag}")
    # A submission archive can be replaced without changing the version.
    if pin.exists():
        hashes = re.findall(r"^\s*SHA256: ([0-9a-f]{64})\s*$", pin.read_text(), re.M)
        archive = f"{package}_{version}.tar.gz"
        assets = [a["digest"] for a in release["assets"] if a["name"] == archive]
        if len(hashes) != 1 or assets != [f"sha256:{hashes[0]}"]:
            raise ValueError(f"{archive} does not match the pinned CRAN submission")


def main():
    package = "huggingfaceR"
    index = gzip.decompress(read_url("https://cran.r-project.org/src/contrib/PACKAGES.gz"))
    version = cran_version(package, index.decode("utf-8"))
    if version is None:
        print(f"{package} is absent from CRAN. Leaving the site unchanged.")
        return
    homepage = read_url(f"https://farach.github.io/{package}/").decode("utf-8")
    if not needs_update(version, homepage):
        print(f"Stable docs already match CRAN {version}.")
        return
    tag = f"v{version}"
    release = json.loads(subprocess.check_output([
        "gh", "api", f"repos/farach/{package}/releases/tags/{tag}"
    ]))
    verify_release(package, version, release, Path(f".github/workflows/cran-{version}.yaml"))
    print(f"Ready to publish {package} {tag}.")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"tag={tag}", file=output)


if __name__ == "__main__":
    main()
