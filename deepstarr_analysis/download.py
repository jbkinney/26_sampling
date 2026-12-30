"""Download and verify the three inputs needed for DeepSTARR inference."""

from pathlib import Path
import subprocess

from study import SOURCES, atomic_save, checked_input, digest


def main():
    destination = Path(__file__).resolve().parents[1] / "downloads"
    destination.mkdir(exist_ok=True)
    for name, source in SOURCES.items():
        path = destination / name
        if not path.exists():
            def fetch(handle):
                subprocess.run(
                    ["curl", "--fail", "--location", "--retry", "2", "--proto", "=https",
                     "--max-time", "300", source["url"]], stdout=handle, check=True,
                )
                if digest(Path(handle.name)) != source["sha256"]:
                    raise ValueError(f"Download checksum mismatch for {name}")

            atomic_save(path, fetch)
        checked_input(path)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
