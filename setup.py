"""
setup.py — Smart dependency installer for UAV Detection PoC
Detects your GPU / CUDA version and installs the correct builds automatically.

Usage:
    python setup.py
"""

import subprocess
import sys
import re
import os


# ─── ANSI colors ─────────────────────────────────────────────────────────────
class C:
    HEADER  = "\033[95m"
    BLUE    = "\033[94m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    RED     = "\033[91m"
    BOLD    = "\033[1m"
    END     = "\033[0m"

def info(msg):    print(f"{C.CYAN}[INFO]{C.END}  {msg}")
def ok(msg):      print(f"{C.GREEN}[OK]{C.END}    {msg}")
def warn(msg):    print(f"{C.YELLOW}[WARN]{C.END}  {msg}")
def error(msg):   print(f"{C.RED}[ERROR]{C.END} {msg}")
def header(msg):  print(f"\n{C.BOLD}{C.HEADER}{msg}{C.END}\n{'─'*50}")


def run(cmd: list[str], check=True) -> subprocess.CompletedProcess:
    """Run a subprocess, streaming output live."""
    info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=check)
    return result


def pip(*args):
    """Call pip via the current Python interpreter."""
    run([sys.executable, "-m", "pip", *args])


# ─── Step 1: Check Python version ────────────────────────────────────────────
def check_python():
    header("Step 1 — Python Version")
    major, minor = sys.version_info[:2]
    info(f"Python {major}.{minor} detected at: {sys.executable}")
    if (major, minor) < (3, 10):
        error("Python 3.10+ is required. Please upgrade.")
        sys.exit(1)
    ok(f"Python {major}.{minor} is supported.")


# ─── Step 2: Detect CUDA version ─────────────────────────────────────────────
def detect_cuda_version() -> str | None:
    """
    Try multiple methods to find the installed CUDA version.
    Returns a string like '12.1', '11.8', or None if no CUDA found.
    """
    # Method 1: nvidia-smi
    try:
        out = subprocess.check_output(
            ["nvidia-smi"], stderr=subprocess.DEVNULL
        ).decode()
        match = re.search(r"CUDA Version:\s*(\d+\.\d+)", out)
        if match:
            return match.group(1)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    # Method 2: nvcc --version
    try:
        out = subprocess.check_output(
            ["nvcc", "--version"], stderr=subprocess.DEVNULL
        ).decode()
        match = re.search(r"release (\d+\.\d+)", out)
        if match:
            return match.group(1)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    # Method 3: Check common CUDA install path on Windows
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        match = re.search(r"v(\d+\.\d+)", cuda_path)
        if match:
            return match.group(1)

    return None


def resolve_torch_index(cuda_ver: str | None) -> tuple[str, str]:
    """
    Map a CUDA version string to the correct PyTorch wheel index URL.
    Returns (cuda_tag, index_url).
    """
    if cuda_ver is None:
        warn("No CUDA detected — falling back to CPU-only PyTorch.")
        warn("Detection will work but will be significantly slower.")
        return "cpu", "https://download.pytorch.org/whl/cpu"

    major, minor = (int(x) for x in cuda_ver.split(".")[:2])

    if (major, minor) >= (12, 4):
        return "cu124", "https://download.pytorch.org/whl/cu124"
    elif (major, minor) >= (12, 1):
        return "cu121", "https://download.pytorch.org/whl/cu121"
    elif (major, minor) >= (11, 8):
        return "cu118", "https://download.pytorch.org/whl/cu118"
    elif (major, minor) >= (11, 7):
        return "cu117", "https://download.pytorch.org/whl/cu117"
    else:
        warn(f"CUDA {cuda_ver} is older than 11.7 — falling back to CPU PyTorch.")
        warn("Consider upgrading CUDA drivers for GPU acceleration.")
        return "cpu", "https://download.pytorch.org/whl/cpu"


def check_cuda():
    header("Step 2 — CUDA Detection")
    cuda_ver = detect_cuda_version()

    if cuda_ver:
        ok(f"CUDA {cuda_ver} detected.")
    else:
        warn("Could not detect CUDA. Is an NVIDIA driver installed?")

    cuda_tag, index_url = resolve_torch_index(cuda_ver)
    info(f"Will install PyTorch build: {cuda_tag}")
    info(f"Index URL: {index_url}")
    return cuda_tag, index_url


# ─── Step 3: Upgrade pip ──────────────────────────────────────────────────────
def upgrade_pip():
    header("Step 3 — Upgrading pip")
    pip("install", "--upgrade", "pip")
    ok("pip upgraded.")


# ─── Step 4: Install PyTorch ──────────────────────────────────────────────────
def install_pytorch(index_url: str):
    header("Step 4 — Installing PyTorch")
    pip(
        "install",
        "torch",
        "torchvision",
        "--index-url", index_url,
    )
    ok("PyTorch installed.")


# ─── Step 5: Install remaining packages ──────────────────────────────────────
PACKAGES = [
    "ultralytics>=8.3.0",
    "opencv-python>=4.9.0",
    "requests>=2.31.0",
    "supervision>=0.21.0",
    "numpy>=1.26.0",
]

def install_packages():
    header("Step 5 — Installing Remaining Dependencies")
    pip("install", *PACKAGES)
    ok("All packages installed.")


# ─── Step 6: Verify installation ─────────────────────────────────────────────
def verify():
    header("Step 6 — Verification")

    checks = {
        "torch":        lambda: __import__("torch").__version__,
        "torchvision":  lambda: __import__("torchvision").__version__,
        "cv2":          lambda: __import__("cv2").__version__,
        "ultralytics":  lambda: __import__("ultralytics").__version__,
        "supervision":  lambda: __import__("supervision").__version__,
        "numpy":        lambda: __import__("numpy").__version__,
    }

    all_ok = True
    for pkg, version_fn in checks.items():
        try:
            ver = version_fn()
            ok(f"{pkg:<15} {ver}")
        except ImportError:
            error(f"{pkg:<15} NOT FOUND — something went wrong.")
            all_ok = False

    # CUDA availability via torch
    print()
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            ok(f"CUDA available via PyTorch — GPU: {gpu_name}")
        else:
            warn("PyTorch installed but CUDA is NOT available.")
            warn("Inference will run on CPU only.")
    except Exception as e:
        error(f"Could not check CUDA: {e}")
        all_ok = False

    return all_ok


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print(f"\n{C.BOLD}{'='*50}")
    print("  UAV Detection PoC — Dependency Setup")
    print(f"{'='*50}{C.END}")

    check_python()
    cuda_tag, index_url = check_cuda()
    upgrade_pip()
    install_pytorch(index_url)
    install_packages()
    success = verify()

    print()
    if success:
        print(f"{C.BOLD}{C.GREEN}✔  Setup complete!{C.END}")
    else:
        print(f"{C.BOLD}{C.RED}✘  Setup finished with errors. Check the output above.{C.END}")
        sys.exit(1)


if __name__ == "__main__":
    main()