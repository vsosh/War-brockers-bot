"""Check local dependencies, HUD templates and model files without a browser session."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib import import_module, metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IR = ROOT / "exp" / "probe32" / "ir"
CHROMIUM = Path("/usr/bin/chromium")


@dataclass(frozen=True)
class VisionBackend:
    name: str
    folder: Path | None = None
    device: str | None = None


def vision_backend():
    """Use bundled IR when installed and allow an explicit OpenVINO selection."""
    folder = os.environ.get("WB_OV_DIR")
    requested_device = os.environ.get("WB_OV_DEVICE")
    if folder is None and DEFAULT_IR.is_dir() and (
        requested_device or util.find_spec("openvino") is not None
    ):
        folder = DEFAULT_IR
    if folder:
        device = (requested_device or "CPU").upper()
        if device not in ("CPU", "GPU"):
            raise ValueError("WB_OV_DEVICE must be CPU or GPU")
        return VisionBackend("openvino", Path(folder).resolve(), device)
    if requested_device:
        raise ValueError("Set WB_OV_DIR to the exported models with WB_OV_DEVICE")
    return VisionBackend("pytorch")


def _playwright_driver():
    # Playwright's sync context can raise a secondary AttributeError if Node
    # exits before initializing. Retain the first useful line from the driver.
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from playwright.sync_api import sync_playwright\nwith sync_playwright():\n    pass",
        ],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=15,
    )
    if result.returncode:
        lines = result.stderr.splitlines()
        detail = next(
            (line.strip() for line in lines if line.startswith("Error:")),
            next((line.strip() for line in lines if "Error:" in line), ""),
        )
        summary = f"Playwright driver exited with status {result.returncode}."
        raise RuntimeError(f"{summary} {detail}".rstrip())


def _chromium(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Chromium executable is unavailable at {path}")


def _hud_templates():
    from assist import hud

    for load in (
        hud.ar_templates, hud.reflex_templates, hud.reflex_rim, hud.mount_template, hud.signatures
    ):
        load()


def _weights():
    from select_model import WEIGHTS

    # The full-frame fallback and optics use more model files than guided crops.
    for name, path in WEIGHTS.items():
        if name == "expanded":
            continue
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise FileNotFoundError(f"Model weights for {name} are unavailable at {path}")


def _openvino(folder, requested_device):
    from assist import ov_cpu
    import openvino

    ov_cpu.verify(folder)
    devices = {device.split(".")[0] for device in openvino.Core().available_devices}
    if requested_device not in devices:
        raise RuntimeError(f"No OpenVINO {requested_device} device available")


def check_runtime(*, with_marks=False, check_driver=True, chromium_path=CHROMIUM):
    """Return JSON-ready startup diagnostics. No page, network or match is opened."""
    report = {
        "ok": False,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": {},
        "backend": None,
        "errors": [],
    }

    def check(name, run, *args):
        try:
            return run(*args)
        except Exception as exc:
            entry = {"check": name, "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, ModuleNotFoundError) and exc.name:
                entry["module"] = exc.name
            report["errors"].append(entry)
            return None

    def load(module, distribution=None):
        imported = import_module(module)
        try:
            installed = metadata.version(distribution or module)
        except metadata.PackageNotFoundError:
            installed = getattr(imported, "__version__", None)
        report["packages"][module.split(".", 1)[0]] = installed if isinstance(installed, str) else None
        return imported

    numpy = check("numpy", load, "numpy")
    opencv = check("opencv", load, "cv2", "opencv-python")
    pillow = check("pillow", load, "PIL", "pillow")
    if all(mod is not None for mod in (numpy, opencv, pillow)):
        check("hud_templates", _hud_templates)
    playwright = check("playwright", load, "playwright.sync_api", "playwright")
    if check_driver and playwright is not None:
        check("playwright_driver", _playwright_driver)
    check("chromium", _chromium, Path(chromium_path))

    if with_marks:
        backend = check("vision_backend", vision_backend)
        if backend is not None:
            report["backend"] = backend.name
            if backend.folder is not None:
                report["model_dir"] = str(backend.folder)
                report["device"] = backend.device
                if check("openvino", load, "openvino") is not None:
                    check("openvino_assets", _openvino, backend.folder, backend.device)
        previous = os.environ.get("YOLO_OFFLINE")
        os.environ["YOLO_OFFLINE"] = "true"
        try:
            with redirect_stdout(sys.stderr):
                check("torch", load, "torch")
                check("torchvision", load, "torchvision")
                check("ultralytics", load, "ultralytics")
        finally:
            if previous is None:
                os.environ.pop("YOLO_OFFLINE", None)
            else:
                os.environ["YOLO_OFFLINE"] = previous
        if all(mod is not None for mod in (numpy, opencv, pillow)):
            check("model_weights", _weights)
    report["ok"] = not report["errors"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marks", action="store_true", help="Check the optional vision stack")
    args = parser.parse_args(argv)
    report = check_runtime(with_marks=args.marks)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
