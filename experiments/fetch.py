"""Fetch or verify the public upstream files at one immutable revision."""

import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

CACHE = Path(__file__).resolve().parent.parent / "cache"

REVISION = "a52bb8db2d091a0de7b7d0b2884858ecee86efa3"
BASE = f"https://raw.githubusercontent.com/javiersc1/ALPCAHUS/{REVISION}/"
CODE = {
    "cluster.jl": "561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4",
    "alpcahus.jl": "0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092",
}
HISTORY = {
    "ekss/trialData.jld": "3d43bee31f2270be9263bb3b7c187c578f2632a3bc75a57184adae80e337b930",
    "goodpts/trialData.jld": "c5a47a9598ec58f2d3b5bc9c8b6cd8d869cf30d3dd9ecd0e49b4790ba1c27bd9",
    "astronomy_spectra/trialData1.jld": "34e072fe39e1faaddd249492a4840cc82cb5436fdc30dface021f3e7ff0ddc10",
    "helperFunctions.jl": "479d746ddb90c8bd0f99c8087694a51299272d9de9e005d9f924ed5d1e81b86d",
}
DATA = {
    "indian_pines/data.jld": "2de687416af72e985f724bda5459abd0fa0dd61268bafc8f04b36e67365748b6",
    "indian_pines/original_data.mat": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
    "indian_pines/truth.mat": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
    "astronomy_spectra/astroData_z1.jld": "f808cd9d45698a9a97b910121fb28c5289b584f4f203b26653edcf2c4008f1c5",
    "astronomy_spectra/astroData_z2_bal.jld": "cb1c0512d8a92b855b6f8219ad8606ef1bfbbc53ef5017079ed8454ebc78715b",
}


def download(rel, preferred=0):
    """Fetch bytes from the same commit using either GitHub endpoint."""
    sources = (
        BASE + rel,
        f"https://api.github.com/repos/javiersc1/ALPCAHUS/contents/{rel}?ref={REVISION}",
    )
    failures = []
    for index in (preferred, 1 - preferred):
        request = Request(
            sources[index],
            headers={
                "User-Agent": "CDSL-data-fetch",
                "Accept": "application/vnd.github.raw+json",
            },
        )
        try:
            with urlopen(request, timeout=30) as response:
                return response.read(), index
        except (OSError, HTTPException) as e:
            failures.append(f"{request.host}: {e}")
    raise OSError(
        f"Could not fetch {rel} at {REVISION}. "
        + " | ".join(failures)
        + ". See docs/reproduction.md for offline transfer."
    )


def verify(cache, entries, offline=True):
    preferred = 0
    for rel, expected in entries.items():
        if rel in HISTORY:
            path = cache / "history" / rel
        else:
            path = cache / ("raw" if rel in CODE else "public") / Path(rel).name
        if path.is_file():
            blob = path.read_bytes()
        elif offline:
            raise FileNotFoundError(f"Provide {path} from {BASE}{rel}")
        else:
            blob, preferred = download(rel, preferred)
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Check {BASE}{rel}")
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(blob)
        print(f"Verified {path.name} {expected}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument(
        "--offline",
        action="store_true",
        help="Verify cached inputs without downloading (data.jld is reconstructible)",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--code-only", action="store_true")
    group.add_argument(
        "--data-only",
        action="store_true",
        help="Fetch all data including the optional class-centered data.jld",
    )
    group.add_argument(
        "--history-only",
        action="store_true",
        help="Download the authors’ historical arrays for a separate audit",
    )
    args = p.parse_args()
    base = args.cache.expanduser().resolve()
    required = dict(
        HISTORY
        if args.history_only
        else CODE
        if args.code_only
        else DATA
        if args.data_only
        else {**CODE, **DATA}
    )
    if (
        not (base / "public" / "data.jld").is_file()
        and not (args.code_only or args.history_only)
        and (args.offline or not args.data_only)
    ):
        required.pop("indian_pines/data.jld")
        print(
            "Reconstructing the class-centered control at evaluation time, with its own array hash."
        )
    verify(base, required, args.offline)
