import ctypes
from pathlib import Path

cuda_libs = Path("cuda_libs").resolve()

try:
    ctypes.WinDLL(str(cuda_libs / "cublas64_12.dll"))
    print("Loaded fine — the DLL and all its dependencies resolved.")
except OSError as e:
    print(f"Failed to load: {e}")