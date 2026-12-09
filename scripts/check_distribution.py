"""Check release artifacts and run the README from an installed distribution."""

import argparse
import importlib.metadata
import math
import re
import sysconfig
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = {"drafts", "local-notes", "sdd", "validation", "vibe", "__pycache__"}
PRIVATE_FILES = {"agents.md", "agents.override.md", "claude.md", "gemini.md"}


def project_metadata():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def check_paths(entries):
    for entry in entries:
        path = PurePosixPath(entry)
        if path.is_absolute() or any(
            part.startswith(".") or part.lower() in PRIVATE_DIRS | PRIVATE_FILES
            for part in path.parts
        ):
            raise SystemExit(f"Unexpected path in distribution: {entry}")


def require_entries(entries, expected):
    missing = set(expected) - set(entries)
    if missing:
        raise SystemExit(f"Missing files: {', '.join(sorted(missing))}")


def check_archives(dist, version):
    stem = f"dl_complexity-{version}"
    wheel = f"{stem}-py3-none-any.whl"
    sdist = f"{stem}.tar.gz"
    actual = {file.name for file in dist.iterdir()}
    if actual != {wheel, sdist}:
        raise SystemExit(f"Expected exactly {wheel} and {sdist}, found {sorted(actual)}")

    with zipfile.ZipFile(dist / wheel) as archive:
        entries = archive.namelist()
        check_paths(entries)
        dist_info = f"{stem}.dist-info"
        require_entries(
            entries,
            {
                "dl_complexity/__init__.py",
                f"{dist_info}/METADATA",
                f"{dist_info}/licenses/LICENSE",
            },
        )
        if any(name.split("/")[0] not in {"dl_complexity", dist_info} for name in entries):
            raise SystemExit("Unexpected top-level content in wheel")

    with tarfile.open(dist / sdist, "r:gz") as archive:
        entries = archive.getmembers()
        check_paths(entry.name for entry in entries)
        if any(
            not (entry.isfile() or entry.isdir())
            or entry.name.split("/")[0] != stem
            for entry in entries
        ):
            raise SystemExit("Unexpected entry in source distribution")
        require_entries(
            (entry.name for entry in entries),
            {
                f"{stem}/{name}"
                for name in (
                    "LICENSE",
                    "README.md",
                    "CITATION.cff",
                    "CHANGELOG.md",
                    "pyproject.toml",
                    "docs/comparison.html",
                    "docs/_static/comparison.js",
                    "docs/_static/handbook.css",
                    "docs/_static/paired-nll.svg",
                    "docs/_static/thresholds.svg",
                    "examples/paper_experiments/results/compare.json",
                    "examples/paper_experiments/results/paired-models.pdf",
                    "src/dl_complexity/__init__.py",
                )
            },
        )
    print(f"Checked contents of {wheel} and {sdist}")


def smoke(version):
    import dl_complexity

    installed = importlib.metadata.version("dl-complexity")
    module_path = Path(dl_complexity.__file__).resolve()
    site_packages = Path(sysconfig.get_path("purelib")).resolve()
    if installed != version or not module_path.is_relative_to(site_packages):
        raise SystemExit(
            f"Expected an installed dl-complexity {version}, got {installed} at {module_path}"
        )

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = re.search(r"^## Quickstart\s*\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    blocks = (
        re.findall(r"^\x60{3}python\n(.*?)^\x60{3}$", quickstart[1], re.M | re.S)
        if quickstart
        else []
    )
    if len(blocks) != 1:
        raise SystemExit("Expected one Python example in the README Quickstart section")

    namespace = {"__name__": "__main__"}
    exec(compile(blocks[0], "README.md Quickstart", "exec"), namespace)
    result = namespace["result"].primary
    if result.unit != "native_ic" or not math.isclose(
        float(result.value), 18.737802626757272, abs_tol=1e-6
    ):
        raise SystemExit(f"Unexpected BIC: {result.value} {result.unit}")
    print(f"dl-complexity {installed}: installed package and README BIC example verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_subparsers(dest="check", required=True)
    checks.add_parser("archives").add_argument("dist", type=Path)
    checks.add_parser("smoke")
    args = parser.parse_args()
    version = project_metadata()["version"]
    if args.check == "archives":
        check_archives(args.dist, version)
    else:
        smoke(version)


if __name__ == "__main__":
    main()
