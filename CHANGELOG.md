# Changelog

What Project ReCity has changed, newest first. The state of every subsystem is in [ROADMAP.md](ROADMAP.md).

## 2026-12-26 — Vice Recomp: standalone Windows exe release

- `vice-recomp.exe` is the recompiler CLI as one Windows console program (Python runtime inside,
  no install, version resource 2026.12.26, new `--version` flag). `scripts/build_vice_exe.py`
  freezes `tools/x64_recomp.py` with a throwaway virtual environment and pinned PyInstaller
  6.22.3, smoke-tests the exe on a hand-made fixture, and writes
  `dist/ViceRecomp-2026.12.26-windows-x64.zip` (`vice-recomp.exe`, `README.txt` from
  `scripts/vice_recomp_readme.txt`, `LICENSE`, `SHA256SUMS.txt`) plus the zip's `.sha256`. The
  version is `VERSION` in `tools/x64_recomp.py`; `--require-qemu` makes the smoke test fail when
  no QEMU is found, and the release workflow uses it.
- The exe bundles no third-party emulator (Unicorn is GPL-2.0-only and cannot be combined with
  this GPL-3.0-or-later code): its `--run` uses `qemu-system-aarch64` (a separate program),
  found by `find_qemu` through `QEMU_AARCH64`, `PATH`, beside `vice-recomp.exe`, or in
  `C:\Program Files\qemu`, and prints a clear error when QEMU is absent.
- `tools/x64_recomp.py` `--run` falls back to the optional `unicorn` Python package when QEMU is
  not installed (`run_image_unicorn`), so the execution tests run without QEMU; `run_kernel`
  picks QEMU when present and appends the unhandled list to a runner error. The kernel boot stub
  initializes the context EFLAGS word to `0x246` (ZF|PF|IF|bit1), the state the native x86-64
  oracle starts from, so the QEMU and Unicorn paths agree.
- `.github/workflows/vice-recomp-release.yml`: a `vice-recomp-*` tag checks the tag against
  `VERSION`, installs QEMU on the Windows runner, runs the recompiler tests, builds with
  `--require-qemu` (so `--run` passes under real QEMU), uploads the zip and checksum, and
  publishes the GitHub release; a manual run only uploads the workflow artifacts.
- Tests: `tests/test_x64_recomp.py` grows to 91 tests (one new `--version` test), uses the shared
  `find_qemu`, and runs the 69 exec tests under QEMU or Unicorn instead of skipping when only
  QEMU is missing. All 91 pass on the development PC under Unicorn; the built exe was checked
  there with `--version`, `--disasm`, `--emit-kernel`, its no-QEMU error, and `--run` with a
  stub emulator from `QEMU_AARCH64` and beside the exe (real QEMU was not installed there, and
  the workflow has not run yet). `docs/mobile.md`, `docs/index.html` and `README.md` are updated.

## 2026-12-26 — arm64 recompiler: register-direct fast paths and flag-model hardening

- `tools/x64_recomp.py` optimizes generated code: common 32/64-bit integer forms emit
  register-direct arm64 without ctx round-trips (`mov`, ALU, `cmp`/`test`, `inc`/`dec`,
  `neg`/`not`, `lea`, shifts and rotates including count-0 and variable-count CL forms,
  `mul`/`imul`, `setcc`, `cmov`, `movzx`/`movsx`/`movsxd`, `bswap`, `xchg`, `push`/`pop`,
  `jcc`/`loop`/`loope`/`loopne`), with 8/16-bit ALU forms widened in registers and arm
  `cset`/`csel` used when one producer covers the condition. A 52-snippet benchmark
  shrinks from 238 to 113 arm64 instructions.
- Correctness fixes found by differential testing against a native x86-64 CPU:
  imm8/imm32 sign-extension in 32/64-bit ALU, test and mov forms; 64-bit shift carry;
  `inc`/`dec`/`neg` AF operand stash and 8/16-bit inc/dec; `or -1` (`mvn`); parity via
  `cbz`/`cbnz`; SIMD, `pushf`, `sahf`/`lahf` and variable-count shifts as flag barriers;
  write-mask merging in `rt_mkflags` so partial writers (`inc`/`dec`/`rol`/`ror`, 8/16-bit
  ops) keep flags they do not write; shift/rotate OF for immediate and variable counts;
  `ctx.res` only updated by producers that write PF/AF; `lahf` bit 1 always set; 2-operand
  `imul` computes the high half before clobbering the low; `cmov` fallback source register;
  `loop`/`loope`/`loopne` ZF check and counter; `repe cmps`/`scas` flag stash; `0x90` and
  multi-byte NOPs decode.
- Second hardening pass: 8/16-bit shifts and rotates now compute on the compact operand
  (values and flags match hardware for counts 0..31, including counts equal to or above
  the width; `shl` OF = MSB(result) ^ CF for every count, `shr` OF only for count 1,
  `sar` OF 0; rotate flags are updated even when the count is a multiple of the width);
  logic-kind producers (`and`/`or`/`xor`/`test`/`popcnt`) clear AF in `rt_mkflags`;
  `sahf`/`lahf` mask the low byte with `0xD5 | 0x02`; `popf` forces bit 1 and IF and
  clears reserved bits 3/5; `jcxz`/`jrcxz` checks RCX by default and ECX with a 67
  prefix, and `loop`/`loope`/`loopne` use RCX or ECX the same way.
- Verified on the development PC (QEMU not installed) with a temporary Unicorn arm64
  harness: all 90 tests pass; 282 base differential snippets plus a 1853-case
  shift/flag/address-size matrix match the native CPU (only the raw stack-address
  comparison of `push rsp; pop` is excluded, its relative value is checked separately).
- Tests: `tests/test_x64_recomp.py` grows from 75 to 90 tests (69 exec tests) with 15 new
  regression tests covering the items above.

## 2026-12-26 — arm64 recompiler: DPPS, DPPD, MPSADBW, PHMINPOSUW

- `tools/x64_recomp.py` adds the last four legacy SSE4.1 mnemonics: `dpps`/`dppd` (masked dot
  product: imm8[7:4] selects the products, imm8[3:0] the result lanes; disabled products are
  +0.0, enabled products are added in the x86 pairwise order `(p0+p1)+(p2+p3)` / `p0+p1`),
  `mpsadbw` (eight sliding 4-byte SADs: imm8[1:0] source offset, imm8[2] destination start,
  imm8[7:3] ignored) and `phminposuw` (minimum unsigned word of the source, index in bits 18:16,
  lowest index wins ties). Coverage is now 225 legacy SIMD mnemonics (SSE through SSE4.1 complete)
  plus `popcnt`.
- Still unhandled (generic hazard, `brk`): `crc32`, `pcmpestr*`/`pcmpistr*`, VEX/AVX, MMX.
  Limits: no MXCSR model; NaN sign/payload of non-sqrt invalid operations can differ; no alignment
  faults.
- Tests: `tests/test_x64_recomp.py` grows from 74 to 75 tests; one encoding for each of the 225 SIMD
  mnemonics is decoded and translated; `ExecSseExtTests` checks 83 more golden results for the four
  new instructions (register and memory sources, self-aliased operands, masked NaN/Inf lanes,
  zero masks, tie and unsigned cases), hand-computed from the Intel operation pseudocode; total
  509 golden checks. These checks ran under Unicorn arm64 emulation on the development PC
  (QEMU was not available there). `docs/mobile.md` and `docs/index.html` are updated.

## 2026-12-26 — arm64 recompiler: SSE3 / SSSE3 / SSE4.1 and popcnt

- `tools/x64_recomp.py` now decodes and translates 221 legacy SIMD mnemonics (SSE, SSE2, SSE3, SSSE3,
  SSE4.1) plus `popcnt`, up from 81. New families: float min/max and the eight-predicate compares,
  `comiss/ucomiss/comisd/ucomisd` and `ptest` flag writers, integer multiply/madd/sad, pack/unpack,
  shuffle and blend (`pshufb`, `palignr`, `pshuflw/hw`, `blend*`, `blendv*`, `pblend*`, `insertps`,
  `extractps`, `pinsr*`, `pextr*`, `pmovsx*`, `pmovzx*`), variable-count shifts, half-lane moves
  (`movhlps/movlhps`, `movddup/movsldup/movshdup`), mask moves (`movmskps/movmskpd/pmovmskb`),
  non-temporal and `lddqu` moves, all `cvt*` incl. scalar `cvtss2si/cvtsd2si` 32/64-bit, SSE3
  `addsub/hadd/hsub`, SSSE3 `phadd/phsub/psign/pabs`, SSE4.1 `round*`, `pmulld/pmuldq`, `packusdw`,
  `pcmpeqq/pcmpgtq` and mixed-width min/max.
- Semantics fixes found against a native x86-64 CPU: `pshuflw/pshufhw` take the untouched half from
  the source, NaN inputs to the four scalar compares set ZF/PF/CF together, `cmpps/cmppd/cmpss/cmpsd`
  predicates ORD and UNORD test both operands for NaN, negative `sqrt*` operands return the x86
  negative QNaN indefinite, REX.W `pextrd/pinsrd` act as `pextrq/pinsrq`, variable right shifts use
  the negated count, and `cvtps2pd` widens single to double.
- Still unhandled (generic hazard, `brk`): `crc32`, `pcmpestr*`/`pcmpistr*`, `dpps/dppd`, `mpsadbw`,
  `phminposuw`, VEX/AVX, MMX. Limits: no MXCSR model; NaN sign/payload of non-sqrt invalid operations
  can differ; no alignment faults.
- Tests: `tests/test_x64_recomp.py` grows from 62 to 74 tests: one encoding for each of the 221 SIMD
  mnemonics is decoded and translated, plus `popcnt`; `ExecSseExtTests` checks 426 golden results
  (register and memory forms, GPR transfers, scalar conversions, variable shifts, flag words,
  popcnt 32/64/memory, lane-wise results, and all eight compare predicates lane by lane with NaN
  mixes) taken from a native x86-64 CPU. `docs/mobile.md` and `docs/index.html` are updated.

## 2026-12-25 — site: the Vice Recomp landing page

- `docs/index.html` is a self-contained GitHub Pages landing page for the arm64 recompiler, named **Vice Recomp**:
  an animated neon "Night Drive" theme with a "Dayglow" light alternate, a synthwave hero scene, feature cards,
  a four-stage pipeline tour, a recorded CLI demo built from the hand-made test fixtures, an honest roadmap and
  FAQ, and ten built-in trophies that unlock as the page is used and persist in `localStorage`. Animations follow
  the system reduced-motion setting, and a header button can turn them on or off. Assets are local
  (`docs/assets/site.css`, `site.js`, `favicon.svg`); `docs/.nojekyll` keeps Pages from running Jekyll.
- Publishing needs no build: push the repository and set Settings → Pages → Source to **Deploy from a branch**,
  branch `main`, folder `/docs`. The page contains no game data.

## 2026-12-25 — arm64 recompiler: legacy SSE/SSE2 subset

- `tools/x64_recomp.py` now decodes and translates legacy (non-VEX) SSE/SSE2 instructions to NEON for the
  arm64 static recompiler. Guest `xmm0`–`xmm15` map to host `v16`–`v31` (`v0`/`v1` scratch); EFLAGS are
  untouched.
- Supported: 16-byte and scalar moves (`movups/movupd/movaps/movapd/movdqa/movdqu/movss/movsd/movd/movq`),
  bitwise ops, packed integer add/sub (wrapping and saturating), min/max, average, compares, immediate
  shifts (`psll*`/`psrl*`/`psra*`, `pslldq`/`psrldq`), packed/scalar `add/sub/mul/div/sqrt`, and `pshufd`.
  Scalar arithmetic and register `movss`/`movsd` preserve the upper lanes; memory loads and `movq xmm,xmm`
  zero them as on x86.
- Unsupported SIMD (VEX/AVX, conversions, unpack/shuffle, integer multiply, SSE3/SSSE3/SSE4, MMX) still
  decodes as a generic hazard and translates to `brk` + `stats["unhandled"]`. The shift group
  `0F 71/72/73` ignores REX.R for the opcode extension as x86 does; the MMX forms of `movd`/`movq`
  (no mandatory prefix) stay hazards.
- New CLI on the same file works on a raw x86-64 function byte file (no game data): `--disasm FILE`,
  `--emit-kernel FILE --out OUT` (flat aarch64 kernel image; exit 1 if any instruction is unhandled),
  and `--run FILE` (translate and run under qemu-system-aarch64, print `R=<guest edi>`).
- Limits: no MXCSR/rounding/denormal model, no alignment faults, x86 indefinite-NaN and NaN payload/sign
  selection are not reproduced (NaN results can differ in sign or payload), and XMM state across calls to
  external helpers is not wired. See `docs/mobile.md`.
- Tests: new tests in `tests/test_x64_recomp.py` cover decode (including REX.R shifts and no-prefix MMX
  hazards), translation coverage for every supported form, hand-built x86-64 execution fixtures for
  integer, float, shift, shuffle, move and flag-preservation cases, oracle-derived 128-bit golden
  results for the bitwise, packed integer, shift and float emitters, and the CLI entry points.

## 2026-12-14 — Release v2026.12.14, VIctory removed

- `ports/victory` (VIctory) and `ports/victory-nvidia` (the NVIDIA patches for it) are removed, with every mention of
  them in the README, AGENTS.md, ports/README.md and docs/related_projects.md. VIctory's upstream repository and its
  fork network are no longer available on GitHub. `ports/` now holds only xcl.
- The work below (Leonida merged, the runtime building again, xcl in `ports/`) reaches `main` as one commit on top of
  the previous `main`. The per-commit history and authorship stay with their upstreams: Leonida's in the
  [GTA6-PC-Port-Archive](https://github.com/Guernica4u/GTA6-PC-Port-Archive) copy and xcl's in
  [ivall/xcl](https://github.com/ivall/xcl). The commit ids quoted in the entries below are from those histories.
- xcl in `ports/xcl` carries local changes (about 2,000 lines) to its D3D12 layer (`hle/d3d12x`: present,
  sparse resources, VRAM, async pipelines), DirectStorage, kernel, GameInput, loader, exception handling and DXC
  recompiler.
- The entries of 2026-11-24 and 2026-11-25 about VIctory are kept as a record; the code they describe is gone.

## 2026-11-25 — VIctory updated again

- `ports/victory` is now [VIctory](https://github.com/Marvisak/VIctory) `main` at `70564ae08` (241 commits; 28
  since `ffe310eb2`). Upstream now draws and shows the world of the first mission's intro (unlit, 1-2 s per
  frame). Among the changes: title memory read by shaders through a page table, FidelityFX on host and console
  paths, 64-bit image atomics, lane masks spilled and combined in compute programs, one host texture per texture
  memory, rectangle lists, shader warm-up and pipeline pre-build from the shader pack (`translate --cache`).
- Same rewrite without `crates/victory-formats/src/bcpack-tables.bin`; the merge base is the tip merged on
  2026-11-24 (`b739b8396`).

## 2026-11-24 — VIctory updated

- `ports/victory` is now [VIctory](https://github.com/Marvisak/VIctory) `main` at `ffe310eb2` (213 commits, 49
  authors; 131 commits since the first import at `d2a4bae1f`). Among them: shaders (waterfall loops over per-lane
  descriptors, `image_sample_o`, packed inline constants, half-float conversions), GPU (CPU-written textures
  uploaded before copies, null vertex buffer slots, 2^18 dynamic descriptor slots), XGameSave and XAsync results.
- Same rewrite as the import: the history comes without `crates/victory-formats/src/bcpack-tables.bin`, and the
  rewritten `d2a4bae1f` is the commit merged the first time (`b2b439c34`), so this is an ordinary merge on top of it.
  [ports/README.md](ports/README.md) now gives the commands.

## 2026-11-24 — Microsoft SDK files removed from the merged history

- One merge in Leonida's history (`e7358e6`, 2026-11-22, "Merge upstream/main into real-bvh-core") committed a
  local `.xwin-cache`: 642 files, 407 MiB of Microsoft's Visual C++ runtime and Windows SDK packages, which their
  licence does not allow us to redistribute. The next commit deleted them, but they stayed in the history.
- Before this branch was first published, `.xwin-cache` was removed from every commit with `git filter-branch`.
  The final tree is byte-identical, and every commit keeps its author, date and message. About 3,000 commits get new
  ids: that merge and its descendants, plus 622 commits GitHub had signed (the rewrite drops their signatures, so
  they and their descendants change too). Leonida's tip `2d53a80` is `8678255` here; the hashes this changelog and
  the README quote from Leonida are its original ones, as in the archive.

## 2026-11-24 — The runtime builds again

Leonida's `2d53a80` did not compile (`gta6rt` and every target with the Xbox device proxy failed). Fixed here:

- `d3d12_xs_device.cpp` called `rt::d3d12::create_console_descriptor_heap` directly, but it is also built into tests
  without the Vulkan layer. Slot 14 now goes through a handler the Vulkan device registers
  (`set_console_descriptor_heap_handler`), like slot 133's; `create_console_descriptor_heap` used a private member and
  a const state.
- That console-heap path is **opt-in, `RECITY_XS_CONSOLE_HEAPS=1`**: the proxy reads 16 bytes past the PC description
  to find a console address, and for PC-shaped callers those are stack bytes. Always on, it crashed
  `d3d12_vulkan_device`, `d3d12_descriptor`, `d3d12_present` and `d3d12_f16_halves`
  ([docs/retail_boot_chain.md](docs/retail_boot_chain.md)).
- `d3d12_console_descriptor_heap_test` did not compile, called the heap proxy's slot 9 with the PC convention instead
  of the Xbox one, and released the device twice. It passes now.
- `runtime/shims/acphal.cpp`: `SHAPE_XMA_CONTEXT` and `SHAPE_PCM_CONTEXT` were 4 bytes short of the sizes their
  `static_assert`s state. Padded at the end; only `sizeof` is used, and where the missing word belongs is unknown.
- `runtime/test/shader_library_test.cpp`: the rebrand had changed the text a precomputed zlib stream decodes to;
  it is "hello hello hello leonida" again, as the stream encodes.

Tested on Windows 11, RTX 3060 Ti, Visual Studio 2022 Build Tools, Release: 258 of 264 ctests pass (`loader` timed
out under `-j4` and passes alone). Still failing: `root_sig`, `d3d12_com`, `d3d12_execute_indirect_validation` and
`d3d12_depth_resolve`, which fail the same way on Leonida's code with these fixes, and `d3d12_vulkan_device`
(`GetResourceTiling` reports a tile count other than 1 for an 8×8 reserved texture), not compared with Leonida.

## 2026-11-24 — xcl and VIctory in `ports/`

- [xcl](https://github.com/ivall/xcl) (`main` at `e50836bdf`, 589 commits, 60 authors) is in `ports/xcl` and
  [VIctory](https://github.com/Marvisak/VIctory) (`main` at `d2a4bae1f`, 82 commits, 20 authors) in `ports/victory`,
  both imported with `git subtree` and their full history. They stay separate programs with their own builds and
  licences; nothing in ReCity's own files links to them or copies them. [ports/README.md](ports/README.md) explains
  the licence line and how to build each.
- xcl is GPL-2.0-only and cannot be combined with ReCity's GPL-3.0-or-later code, so it sits next to it as a
  separate work.
- VIctory's history was rewritten without `crates/victory-formats/src/bcpack-tables.bin` (BCPack constant tables that
  VIctory's own asset policy says are not its authors' work and not under its licence). Its `.gitignore` now keeps
  that file out, and the port needs a local copy to build.
- `scripts/check_no_game_data.py` and the extension check of the No Game Data workflow pass with both ports.

## 2026-11-24 — Upstream Leonida merged

- Leonida's history up to `2d53a80` (2026-11-23), 9,627 commits by more than 650 authors, is merged into ReCity
  with every author kept. The original repository is no longer on GitHub; the history comes from the
  [GTA6-PC-Port-Archive](https://github.com/Guernica4u/GTA6-PC-Port-Archive) copy (branch `leonida/main`).
- What it brings, among others: root signatures, pipelines, draws and `PresentX` on the D3D12 → Vulkan layer, a GPU
  BVH builder for ray tracing, a clean-room BCPack decoder (BC1–BC7), 382,781 models decoded, a mod manager
  (`Mods.bat`, [docs/modding.md](docs/modding.md)), a progress dashboard
  ([docs/progress_dashboard.md](docs/progress_dashboard.md)) and translated quick starts in `docs/i18n/`.
- The imported tree follows the ReCity names: `RECITY_*` variables, the `recity::` namespace, `recity_*` file names
  (`tools/recity_mods.py`, `tools/recity_tui.py`, `runtime/xma_decoder/recity_xma2_decoder.h`). Links to the
  deleted repository's issues and pull requests are kept as text ("Leonida #313"); links to its commits point here.
- Both sides had fixed the same two bugs: `gta6rt` with more than one mode flag, and `tools/save_keys.py` warnings
  without the file name. Leonida's versions are kept, with ReCity's tests on top.
- The name is one letter shorter than Leonida's, and four fixed-size strings depended on it: `tools/awc_opus.py`
  and `tools/opus_tags.py` keep their Ogg Opus vendor string 8 bytes long (`recity` plus two spaces) as their length
  field and `tests/test_opus_tags.py` expect; the
  GameInput aggregate device id in `runtime/shims/gameinput.cpp` gets one more `\0` so its 32-byte copy no longer
  reads past the literal; the default package identifier stays 32 characters
  (`ReCityPackageIdentifier000000000`).
- The Arabic quick start linked to two README sections that only Leonida's README had; it now links to
  [Where we are](README.md#-where-we-are) and the Linux part of [docs/BUILDING.md](docs/BUILDING.md#linux).
- Known: 28 of the 454 Python test files fail on Windows here, and fail the same way on Leonida's `2d53a80`
  without the merge (directory permissions under Windows, tests out of step with their tools). They are not
  caused by the merge and are left for follow-up.
- The README credits Leonida's contributors, the archive, and two related projects whose research is cited, with no
  code taken: [xcl](https://github.com/ivall/xcl) (GPL-2.0-only) and [VIctory](https://github.com/Marvisak/VIctory)
  (GPL-3.0). [docs/related_projects.md](docs/related_projects.md) gains a VIctory entry.

## 2026-11-22 — New README and build guide

- The README is rewritten from scratch: a short pitch, a pipeline diagram, a progress table, a three-line quick
  start, a map of the repository, a FAQ and how to join in. CI badges show the state of `main`.
- The detailed build instructions moved to a new guide, [docs/BUILDING.md](docs/BUILDING.md): the five stages, every
  option, wave64, getting an `llvm-mc` with AMDGPU, the runtime build with or without Ninja, Linux and Wine, and
  troubleshooting.

## 2026-11-22 — Project ReCity

### Identity

- New name, Project ReCity, and a new logo (`assets/logo.svg`).
- Environment variables are now `RECITY_*` (for example `RECITY_GAME_DIR`, `RECITY_W64_EMULATE`,
  `RECITY_VK_VALIDATION`), the C++ namespace is `recity::`, and CMake options are `RECITY_SDL3`,
  `RECITY_SDL3_FETCH` and `RECITY_D3D12_SHIM_TESTS`.
- The build output defaults to `Documents\ReCity`; the saves and `llvm-mc` helper folders moved to
  `%LOCALAPPDATA%\ReCity`.
- README, contributing guide, agent guide and issue templates point to this repository, with a roadmap
  ([ROADMAP.md](ROADMAP.md)) and this changelog.

### Fixes

- `gta6rt` accepted several mode flags together: `--dry-run --run <exe>` initialised the modules and called the
  entry point, the opposite of a dry run. It now requires exactly one of `--dry-run`, `--init` and `--run` and
  prints the usage otherwise. New ctests: `gta6rt_rejects_two_modes`, `gta6rt_rejects_init_and_run`.
- `tools/save_keys.py`: the warnings for a truncated or lying JSAV header did not say which file they were about,
  so a batch over a saves folder could not tell the broken save apart. Each warning now starts with the file path.
  New tests in `tests/test_save_keys.py`.

### Documentation

- The Windows runtime build works without Ninja, using the Visual Studio generator (see [AGENTS.md](AGENTS.md)).
