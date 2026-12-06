"""Build the Ascend 910B OPP with the project's active CANN toolkit."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
VENDOR = "neurow"


def build(output, toolkit, soc):
    msopgen = shutil.which("msopgen")
    if not msopgen:
        msopgen = toolkit / "python/site-packages/bin/msopgen"
        if not msopgen.is_file():
            raise SystemExit("CANN msopgen missing. Source the toolkit's set_env.sh first.")

    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="build-", dir=output))
    project = run / "NeuRowSpmm"
    subprocess.run([
        msopgen, "gen", "-i", HERE / "neu_row_spmm.json", "-c", f"ai_core-{soc}",
        "-lan", "cpp", "-out", project,
    ], check=True)
    for directory, destination in (("host", "op_host"), ("device", "op_kernel")):
        for src in (HERE / directory).iterdir():
            if src.suffix in {".h", ".cpp"}:
                shutil.copy2(src, project / destination / src.name)

    cmake = project / 'op_kernel' / 'CMakeLists.txt'
    cmake.write_text('npu_op_kernel_options(ascendc_kernels ALL OPTIONS -O2)\n' + cmake.read_text())
    preset = project / "CMakePresets.json"
    config = json.loads(preset.read_text())
    settings = next(item for item in config["configurePresets"] if item["name"] == "default")
    for key, kind, value in (
        ("ENABLE_BINARY_PACKAGE", "BOOL", "True"),
        ("vendor_name", "STRING", VENDOR),
        ("ASCEND_CANN_PACKAGE_PATH", "PATH", str(toolkit)),
        ("ASCEND_COMPUTE_UNIT", "STRING", "ascend910b"),
        ("ASCEND_PYTHON_EXECUTABLE", "FILEPATH", sys.executable),
    ):
        settings["cacheVariables"][key] = {"type": kind, "value": value}
    preset.write_text(json.dumps(config, indent=2))
    subprocess.run(["bash", "build.sh"], cwd=project, check=True)

    packages = list((project / "build_out").glob("*.run"))
    if len(packages) != 1:
        raise RuntimeError(f"Expected one OPP package under {project}/build_out, found {packages}")
    # Install each build separately. A failed or concurrent build cannot replace
    # the OPP used by existing benchmarks or edit the system CANN installation.
    install = run / "opp"
    install.mkdir()
    subprocess.run(["bash", packages[0], f"--install-path={install}"], check=True)
    # CANN OPP installers have used both custom-prefix layouts.
    candidates = (install / "vendors" / VENDOR, install / VENDOR)
    vendor = next((path for path in candidates if (path / "op_api/lib/libcust_opapi.so").is_file()), None)
    if vendor is None:
        raise RuntimeError(f"ACLNN library for {VENDOR} missing from {install}")
    lib = vendor / "op_api/lib"
    script = run / "env.sh"
    script.write_text(
        f"export ASCEND_CUSTOM_OPP_PATH={shlex.quote(str(vendor))}${{ASCEND_CUSTOM_OPP_PATH:+:${{ASCEND_CUSTOM_OPP_PATH}}}}\n"
        f"export LD_LIBRARY_PATH={shlex.quote(str(lib))}${{LD_LIBRARY_PATH:+:${{LD_LIBRARY_PATH}}}}\n"
    )
    script.replace(output / "env.sh")
    print(f"Installed NeuRowSpmm. Run: source {shlex.quote(str(output / 'env.sh'))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "build-ascend")
    parser.add_argument("--toolkit", type=Path, default=os.environ.get("ASCEND_HOME_PATH"))
    parser.add_argument("--soc", default="ascend910B3")
    args = parser.parse_args()
    if not args.toolkit or not args.toolkit.is_dir():
        parser.error("source CANN's set_env.sh or pass --toolkit /path/to/ascend-toolkit/latest")
    build(args.output.resolve(), args.toolkit.resolve(), args.soc)
