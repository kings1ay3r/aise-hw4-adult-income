"""Download the UCI Adult dataset and verify it is byte-identical to the version used in the report.
Run: python -m src.get_data
"""
import hashlib
import io
import urllib.request
import zipfile

from .data import RAW

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SHA256 = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not all((RAW / n).exists() for n in SHA256):
        with urllib.request.urlopen(URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        for name in [*SHA256, "adult.names"]:
            (RAW / name).write_bytes(z.read(name))
    for name, expected in SHA256.items():
        got = hashlib.sha256((RAW / name).read_bytes()).hexdigest()
        status = "OK" if got == expected else "MISMATCH (results may differ)"
        print(f"{name}: {status}")


if __name__ == "__main__":
    main()
