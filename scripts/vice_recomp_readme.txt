Vice Recomp {version} - Windows x64
========================================

Vice Recomp is the arm64 arm of Project ReCity: a static recompiler from x86-64 to arm64.
vice-recomp.exe is its command-line tool: decode x86-64 machine code, translate a function
to arm64, and run the translated function as a flat arm64 kernel image.

The exe contains no game files and no third-party emulator. Python is bundled, so decoding
and translating need nothing else. It is not code-signed, so Windows SmartScreen may ask for
confirmation the first time you run it.

Quick start (decode and translate)
----------------------------------
Open a terminal in this folder and write a tiny function (these bytes are "mov edi,42; ret"):

  powershell -NoProfile -Command "[IO.File]::WriteAllBytes('f.bin', [byte[]](0xbf,0x2a,0,0,0,0xc3))"

Then run:

  vice-recomp.exe --disasm f.bin
  vice-recomp.exe --emit-kernel f.bin --out kernel.bin
  vice-recomp.exe --version
  vice-recomp.exe --help

Running translated code (--run)
-------------------------------
--run executes the flat arm64 kernel image on qemu-system-aarch64 with semihosting. QEMU is
a separate program (GPL-2.0) and is not included. Install QEMU for Windows: the default
install folder (C:\Program Files\qemu) is found automatically. Otherwise put
qemu-system-aarch64.exe on PATH, set QEMU_AARCH64 to its full path, or copy it next to
vice-recomp.exe.

With QEMU ready:

  vice-recomp.exe --run f.bin

prints R=0000002a (the guest edi when the function returns). Without QEMU, --run stops with
an error that says so. --disasm and --emit-kernel do not need QEMU.

Options
-------
  --version              print the version and exit
  --disasm FILE          decode a raw x86-64 byte file and print every instruction
  --emit-kernel FILE     translate FILE to a flat aarch64 kernel image (needs --out); exits 1
                         when any instruction is unhandled
  --out FILE             output file for --emit-kernel
  --run FILE             translate and run FILE; prints R=<guest edi>
  --base VA              guest base address (default 0 for --disasm, 0x46000000 for
                         --emit-kernel and --run)

What's in the box
-----------------
  vice-recomp.exe   the recompiler, built from tools/x64_recomp.py
  README.txt        this file
  LICENSE           GNU General Public License v3.0
  SHA256SUMS.txt    SHA-256 of vice-recomp.exe

  Check the exe against the checksum with:
    powershell -NoProfile -Command "(Get-FileHash vice-recomp.exe -Algorithm SHA256).Hash"

Source, tests and limits
------------------------
The source, the design notes (docs/mobile.md) and the hand-built test suite
(tests/test_x64_recomp.py) are in the Project ReCity repository. The integer subset and the
legacy SSE, SSE2, SSE3, SSSE3 and SSE4.1 instructions plus popcnt are implemented; anything
else is reported as unhandled instead of being guessed. From source, the tests run under
qemu-system-aarch64 or the optional unicorn Python package.

License
-------
Vice Recomp is free software under the GNU General Public License v3.0 or later (see
LICENSE). It comes with ABSOLUTELY NO WARRANTY. Not affiliated with or endorsed by the game's
developer or publisher. No game files are included.
