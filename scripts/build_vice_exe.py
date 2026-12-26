"""Build the Vice Recomp Windows release: vice-recomp.exe, its zip and its SHA-256.

    python -I scripts/build_vice_exe.py [--out-dir DIR] [--require-qemu]

What it does:
  1. reads VERSION from tools/x64_recomp.py;
  2. makes a throwaway virtual environment in the system temp folder (the system Python is not
     changed) and installs the pinned PyInstaller there;
  3. freezes tools/x64_recomp.py into one console program, vice-recomp.exe, with a Windows
     version resource. Only the project's own code and the Python runtime go in: no third-party
     emulator is bundled, so `--run` uses qemu-system-aarch64 when it is installed;
  4. smoke-tests the exe (--version, --disasm, --emit-kernel, and --run with QEMU when the build
     machine has one, else the clear "needs qemu-system-aarch64" error; --require-qemu turns a
     missing QEMU into a failed build);
  5. writes to OUT (default: dist/):
       vice-recomp.exe
       ViceRecomp-<version>-windows-x64.zip         (exe, README.txt, LICENSE, SHA256SUMS.txt)
       ViceRecomp-<version>-windows-x64.zip.sha256

`README.txt` in the zip is scripts/vice_recomp_readme.txt with {version} filled in. Needs
Windows, Python 3.12 or newer and network access for pip. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(ROOT, "tools", "x64_recomp.py")
LICENSE = os.path.join(ROOT, "LICENSE")
README_TEMPLATE = os.path.join(ROOT, "scripts", "vice_recomp_readme.txt")
PYINSTALLER = "6.22.3"

sys.path.insert(0, os.path.join(ROOT, "tools"))
import x64_recomp  # noqa: E402

FIXTURE = bytes.fromhex("bf2a000000c3")          # mov edi,42; ret


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def version_resource(version):
    """PyInstaller --version-file text (the VSVersionInfo literal) for `version`."""
    parts = ([int(p) for p in re.findall(r"\d+", version)] + [0, 0, 0, 0])[:4]
    v = tuple(parts)
    return (
        "# UTF-8\n"
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers={v},\n"
        f"    prodvers={v},\n"
        "    mask=0x3f,\n"
        "    flags=0x0,\n"
        "    OS=0x40004,\n"
        "    fileType=0x1,\n"
        "    subtype=0x0,\n"
        "    date=(0, 0)\n"
        "  ),\n"
        "  kids=[\n"
        "    StringFileInfo([\n"
        "      StringTable(\n"
        "        '040904B0',\n"
        "        [StringStruct('CompanyName', 'Project ReCity'),\n"
        "         StringStruct('FileDescription', 'Vice Recomp: x86-64 to arm64 static recompiler'),\n"
        f"         StringStruct('FileVersion', '{version}'),\n"
        "         StringStruct('InternalName', 'vice-recomp'),\n"
        "         StringStruct('LegalCopyright', 'GNU General Public License v3.0 or later'),\n"
        "         StringStruct('OriginalFilename', 'vice-recomp.exe'),\n"
        "         StringStruct('ProductName', 'Vice Recomp'),\n"
        f"         StringStruct('ProductVersion', '{version}')])\n"
        "    ]),\n"
        "    VarFileInfo([VarStruct('Translation', [1033, 1200])])\n"
        "  ]\n"
        ")\n"
    )


def smoke_test(exe, version, require_qemu=False):
    """Run the built exe on a hand-made fixture; returns a line on what --run did."""
    qemu = x64_recomp.find_qemu()
    if require_qemu and not qemu:
        raise SystemExit("smoke test: --require-qemu was given but qemu-system-aarch64 was not found "
                         "(install QEMU, or set QEMU_AARCH64 to it)")
    env = dict(os.environ)
    env["QEMU_AARCH64"] = qemu or os.path.join(tempfile.gettempdir(), "no-such-qemu.exe")
    with tempfile.TemporaryDirectory(prefix="vice-recomp-smoke-") as d:
        src = os.path.join(d, "f.bin")
        with open(src, "wb") as f:
            f.write(FIXTURE)

        def call(*args):
            return subprocess.run([exe, *args], capture_output=True, text=True, env=env, timeout=60)

        p = call("--version")
        if p.returncode != 0 or p.stdout.strip() != f"vice-recomp {version}":
            raise SystemExit(f"smoke test: --version said {p.stdout!r} {p.stderr!r} (exit {p.returncode})")

        p = call("--disasm", src)
        if p.returncode != 0 or "mov" not in p.stdout or "ret" not in p.stdout:
            raise SystemExit(f"smoke test: --disasm failed: {p.stdout!r} {p.stderr!r}")

        dst = os.path.join(d, "kernel.bin")
        p = call("--emit-kernel", src, "--out", dst)
        if p.returncode != 0 or "2 translated, 0 unhandled" not in p.stdout or not os.path.getsize(dst):
            raise SystemExit(f"smoke test: --emit-kernel failed: {p.stdout!r} {p.stderr!r}")

        p = call("--run", src)
        if qemu:
            if p.returncode != 0 or "R=0000002a" not in p.stdout:
                raise SystemExit(f"smoke test: --run with QEMU failed: {p.stdout!r} {p.stderr!r}")
            return f"--run under QEMU ({qemu}) printed R=0000002a"
        if p.returncode != 1 or "qemu-system-aarch64" not in p.stderr:
            raise SystemExit("smoke test: --run without QEMU should fail with a clear error, got "
                             f"exit {p.returncode}: {p.stdout!r} {p.stderr!r}")
        return "--run without QEMU failed with the expected message (no QEMU on this build machine)"


def build(out_dir, keep_temp=False, require_qemu=False):
    if os.name != "nt":
        raise SystemExit("vice-recomp.exe is built on Windows only (this is not Windows)")
    version = x64_recomp.VERSION
    with open(README_TEMPLATE, encoding="utf-8") as f:
        readme = f.read().replace("{version}", version)
    zip_name = f"ViceRecomp-{version}-windows-x64.zip"
    os.makedirs(out_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="vice-recomp-build-")
    try:
        venv = os.path.join(tmp, "venv")
        run([sys.executable, "-m", "venv", venv])
        vpy = os.path.join(venv, "Scripts", "python.exe")
        run([vpy, "-m", "pip", "install", "--disable-pip-version-check", "--quiet",
             f"pyinstaller=={PYINSTALLER}"])
        ver_file = os.path.join(tmp, "version.txt")
        with open(ver_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(version_resource(version))
        stage = os.path.join(tmp, "stage")
        run([vpy, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--console",
             "--name", "vice-recomp", "--distpath", stage, "--workpath", os.path.join(tmp, "work"),
             "--specpath", tmp, "--version-file", ver_file, ENTRY])
        built = os.path.join(stage, "vice-recomp.exe")
        if not os.path.isfile(built):
            raise SystemExit("PyInstaller did not write vice-recomp.exe")
        print("smoke:", smoke_test(built, version, require_qemu))

        exe_out = os.path.join(out_dir, "vice-recomp.exe")
        shutil.copy2(built, exe_out)
        exe_sha = sha256_file(exe_out)
        zip_path = os.path.join(out_dir, zip_name)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(exe_out, "vice-recomp.exe")
            z.writestr("README.txt", readme)
            z.write(LICENSE, "LICENSE")
            z.writestr("SHA256SUMS.txt", f"{exe_sha}  vice-recomp.exe\n")
        zip_sha = sha256_file(zip_path)
        sum_path = zip_path + ".sha256"
        with open(sum_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{zip_sha}  {zip_name}\n")
        print(f"exe:  {exe_out} ({os.path.getsize(exe_out)} bytes)")
        print(f"      sha256 {exe_sha}")
        print(f"zip:  {zip_path} ({os.path.getsize(zip_path)} bytes)")
        print(f"      sha256 {zip_sha}")
        print(f"sum:  {sum_path}")
    finally:
        if keep_temp:
            print("kept:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the Vice Recomp Windows exe release zip")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "dist"), metavar="DIR",
                   help="where to write vice-recomp.exe, the release zip and its .sha256 (default: dist/)")
    p.add_argument("--require-qemu", action="store_true",
                   help="fail when qemu-system-aarch64 is not found, so --run must pass under real QEMU")
    p.add_argument("--keep-temp", action="store_true", help="keep the temporary build folder")
    args = p.parse_args(argv)
    build(os.path.abspath(args.out_dir), keep_temp=args.keep_temp, require_qemu=args.require_qemu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
