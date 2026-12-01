from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run_command(command: list[str], timeout: int = 15) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if not executable:
        return {"available": False, "command": command[0]}
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        return {
            "available": True,
            "return_code": result.returncode,
            "stdout": result.stdout.strip()[:12000],
            "stderr": result.stderr.strip()[:3000],
        }
    except Exception as exc:  # optional diagnostics must not abort the audit
        return {"available": True, "error": f"{type(exc).__name__}: {exc}"}


def _is_wsl() -> bool:
    for candidate in (Path("/proc/version"), Path("/proc/sys/kernel/osrelease")):
        try:
            if "microsoft" in candidate.read_text(encoding="utf-8", errors="ignore").lower():
                return True
        except OSError:
            pass
    return False


def collect_environment(project_root: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_scope": "host_where_this_script_is_executed",
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "supported_target": sys.version_info[:2] == (3, 11),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "is_wsl": _is_wsl(),
        },
        "conda": {
            "active_environment": os.environ.get("CONDA_DEFAULT_ENV"),
            "prefix": os.environ.get("CONDA_PREFIX"),
            "version": _run_command(["conda", "--version"]),
        },
        "cpu": {"logical_count": os.cpu_count()},
        "cuda_environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "LD_LIBRARY_PATH_present": bool(os.environ.get("LD_LIBRARY_PATH")),
        },
        "project_root": str(project_root.resolve()),
        "disk": {},
        "pytorch": {"installed": False},
        "nvidia_smi": _run_command([
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version,pci.bus_id",
            "--format=csv,noheader"
        ]),
    }

    try:
        import psutil
        vm = psutil.virtual_memory()
        report["memory"] = {
            "total_bytes": vm.total,
            "available_bytes": vm.available,
            "used_percent": vm.percent,
        }
    except ImportError:
        report["memory"] = {"available": False, "reason": "psutil not installed"}

    for label, path in {"project": project_root, "home": Path.home()}.items():
        try:
            usage = shutil.disk_usage(path if path.exists() else path.parent)
            report["disk"][label] = {
                "path": str(path), "total_bytes": usage.total,
                "used_bytes": usage.used, "free_bytes": usage.free,
            }
        except OSError as exc:
            report["disk"][label] = {"error": str(exc)}

    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        torch_info: dict[str, Any] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": cuda_available,
            "device_count": torch.cuda.device_count() if cuda_available else 0,
            "devices": [],
        }
        if cuda_available:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                torch_info["devices"].append({
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": props.total_memory,
                    "free_memory_bytes": free_bytes,
                    "process_allocated_memory_bytes": torch.cuda.memory_allocated(index),
                    "device_used_memory_bytes": total_bytes - free_bytes,
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                    "multi_processor_count": props.multi_processor_count,
                })
        report["pytorch"] = torch_info
    except ImportError:
        report["pytorch"] = {"installed": False, "reason": "torch is not installed"}
    except Exception as exc:
        report["pytorch"] = {"installed": True, "diagnostic_error": f"{type(exc).__name__}: {exc}"}

    torch_info = report["pytorch"]
    report["readiness"] = {
        "python_311": report["python"]["supported_target"],
        "pytorch_installed": bool(torch_info.get("installed")),
        "cuda_available": bool(torch_info.get("cuda_available", False)),
        "gpu_name_detected": bool(torch_info.get("devices")),
        "note": "CUDA is optional for Phase 0/1 CPU audits; target workstation CUDA must be checked by running this script on that workstation.",
    }
    return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Read-only NeuroChunk local environment audit")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="reports/phase0_environment.json")
    args = parser.parse_args()
    root = Path(args.project_root).expanduser().resolve()
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = root / output
    report = collect_environment(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
