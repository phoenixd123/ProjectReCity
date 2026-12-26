# Mobile / arm64 port notes

The PC port works because the Xbox Series CPU is x86-64, the same ISA a PC runs; `runtime/` maps the
PE image and executes it natively. On Apple silicon that stops working for exactly one reason: the
guest is x86-64 and the host is arm64. Everything else (PE loading, import shims, D3D12→graphics,
assets) is a port of layers that already exist. This note records the design and the current state
of the x86-64 → arm64 groundwork.

## Route

- **Static/AOT recompilation** is the only clean iOS path: lift the exe's `.text` to arm64 ahead of
  time and ship a plain arm64 binary — no JIT entitlement, no sandbox fights. `.pdata` gives exact
  function boundaries (the same table `RtlAddFunctionTable` uses for SEH on the PC side), so the
  recompiler can enumerate code without guessing; `.xdata` unwinding has to be re-emitted as arm64
  unwind info or handled in the translated prologue/epilogue, which is the genuinely hard part.
- **Dynamic translation (FEX/Box64-style)** is the fallback on Android, where JIT and Vulkan are
  unrestricted; on iOS it needs `com.apple.developer.cs.jit` or workarounds and is not the plan.
- **arm64 macOS first, iOS second.** Same ISA, same Metal, same Mach kernel, but no entitlement
  fights and debuggable. If "mobile" matters more than "iOS", Android is dramatically easier:
  native Vulkan (the whole GPU layer ports) plus unrestricted JIT.
- Graphics on Apple: **MoltenVK** over the existing Vulkan backend for a first pixel (no
  conservative raster / geometry shaders in Metal — needs fallbacks), or **SPIRV-Cross → MSL**
  for a native Metal backend longer term.

## What exists today

| Piece | Where | State |
|---|---|---|
| x86-64 decoder | `tools/x64_recomp.py` `disasm`/`decode_one` | prefixes/REX, ModRM+SIB, RIP-relative and moffs addressing, hi8 regs (`ah`/`ch`/`dh`/`bh`), `Iv`/`Iz`/`J` immediates incl. imm64, groups 1–5/8/15/1A/11, legacy SSE/SSE2/SSE3/SSSE3/SSE4.1 subset and `popcnt` (below), VEX/EVEX stubs |
| arm64 assembler | `tools/x64_recomp.py` `Asm` | integer/logical/bitfield/shift/multiply/load-store/branch/system encoders, label fixups, `li()` with `pad4` for self-referential constant materialization; NEON encoders for vector/scalar FP arithmetic, logic, packed integer, shifts, lane insert/extract, `ext` and `tbl` |
| Translator | `tools/x64_recomp.py` `FunctionTranslator` | linear-sweep over decoded insns; common 32/64-bit integer forms emit register-direct arm64; lazy flag analysis picks arm-NZCV when one producer covers a consumer, else materializes canonical x86 EFLAGS in the ctx block with write masks; unsupported insns (including SIMD outside the SSE subset) emit `brk` and land in `stats["unhandled"]` |
| Dispatch runtime | `tools/x64_recomp.py` `emit_rt` | `rt_dispatch` (guest pc → host pc through a generated table), `rt_mkflags` (NZCV+operands → canonical x86 EFLAGS; preserves NZCV), `rt_print` (semihosting result output) |
| Verification | `tools/x64_recomp.py` `build_test_kernel`/`run_kernel` | flat kernel image → `qemu-system-aarch64 -M virt -cpu cortex-a53 -kernel -semihosting`, or Unicorn's arm64 CPU (`run_image_unicorn`) when QEMU is absent; guest `ret` off the sentinel stack exits and prints `R=xxxxxxxx` (guest edi) |
| CLI | `tools/x64_recomp.py` `main` | raw x86-64 function file → `--disasm FILE` (decode listing), `--emit-kernel FILE --out OUT` (flat aarch64 kernel image; exit 1 if any insn is unhandled), `--run FILE` (translate and execute under qemu or Unicorn, prints `R=<guest edi>`), `--version`; `--base VA` overrides the guest base; the same CLI ships as `vice-recomp.exe` (below) |
| PE census | `tools/recomp_census.py` | walks every `.pdata` function, decodes + translates it, reports coverage %, hazard mnemonics, indirect control flow, unwind-info flags |
| Tests | `tests/test_x64_recomp.py`, `tests/test_recomp_census.py` | 91 recompiler + 7 census tests, hand-built byte fixtures only; includes SIMD decode/translate/exec fixtures whose expected values come from a native x86-64 CPU (the `dpps/dppd/mpsadbw/phminposuw` checks are hand-computed from the Intel pseudocode); exec tests run under QEMU or the optional `unicorn` package and skip only when neither is available |

### Windows exe release

`scripts/build_vice_exe.py` (Windows, Python 3.12 or newer, network for pip) freezes the CLI into one
console program, `dist/vice-recomp.exe`, with a Windows version resource and the Python runtime
inside. It makes a throwaway virtual environment in the temp folder, installs the pinned
PyInstaller (`6.22.3`) there, smoke-tests the exe (`--version`, `--disasm`, `--emit-kernel`, and
`--run` under QEMU; `--require-qemu` makes a missing QEMU fail the build), then writes
`dist/ViceRecomp-<version>-windows-x64.zip` (exe, `README.txt` from
`scripts/vice_recomp_readme.txt`, `LICENSE`, `SHA256SUMS.txt`) and the zip's `.sha256`. The
version comes from `VERSION` in `tools/x64_recomp.py`.

The exe carries only the project's own code (GPL-3.0-or-later) and the Python runtime. It
bundles no emulator: `--run` executes the kernel image with `qemu-system-aarch64` (GPL-2.0, a
separate program) and otherwise stops with an error that says what to install. `find_qemu` in
`tools/x64_recomp.py` is the one lookup: `QEMU_AARCH64`, `PATH`, beside a frozen
`vice-recomp.exe`, then `C:\Program Files\qemu`. The Python source keeps the `unicorn` fallback
for source runs and tests; Unicorn is GPL-2.0-only, so it stays an optional user-installed
package and is never packaged into the exe (the same licence line as `ports/xcl`, see
[`ports/README.md`](../ports/README.md)).

`.github/workflows/vice-recomp-release.yml` builds the zip on `windows-latest` when a tag
`vice-recomp-*` is pushed: it checks that the tag matches `VERSION`, installs QEMU, runs
`tests/test_x64_recomp.py`, builds with `--require-qemu`, uploads the zip and checksum as
workflow artifacts, and publishes the GitHub release with them. A manual run builds the
artifacts without publishing.

### Translator contract (as implemented)

- Guest regs `rax`–`r15` → host `x19`–`x27`, `x9`–`x15` (`GMAP`); `x28` = guest ctx pointer,
  `x16` = dispatch target, `x17`/`x30` scratch/link, `x0`–`x3` temps.
- Ctx block: `+0x00` canonical x86 EFLAGS dword, `+0x08` last result, `+0x10`/`+0x18` last
  operands (for AF/PF reconstruction), `+0x38` the semihosting exit block in test images.
- Flag model: arithmetic runs on arm NZCV directly when the last flag writer is a single
  producer that covers every flag a consumer needs (`_flag_analysis`, `_producer_ok`); otherwise
  producers materialize x86 EFLAGS through `rt_mkflags` and consumers read the ctx word.
  `rt_mkflags` merges with a per-mnemonic write mask, so partial writers (`inc`/`dec`,
  `rol`/`ror`, 8/16-bit ops) keep the flags they do not write; logic-kind producers
  (`and`/`or`/`xor`/`test`/`popcnt`) clear AF. Clobberers (SIMD, `pushf`, `sahf`/`lahf`,
  unknown flag effects) are barriers; variable-count shifts are flag-transparent for liveness
  but never on the arm fast path (count 0 keeps flags; `shl` OF = MSB(result) ^ CF for every
  count, `shr` OF = MSB(operand) only for count 1 and 0 otherwise, `sar` OF = 0; rotate flags
  update even when the count is a multiple of the width). Sub-kind producers carry inverted C
  (arm borrow ≠ x86 borrow); `popf`/`sahf` reconstruct NZCV from the x86 word and mask the
  reserved bits (`sahf`/`lahf`: low byte `0xD5 | 0x02`; `popf`: bit 1 and IF forced, bits 3/5
  cleared); `lahf` always sets bit 1; `ctx.res`/`ctx.A`/`ctx.B` hold the unwidened
  result/operands for PF and AF and only producers that write P or A update them;
  `rt_mkflags` restores NZCV before returning so calls can't clobber it.
- Codegen: common 32/64-bit integer forms emit register-direct arm64 without ctx round-trips
  (`mov`, ALU, `cmp`/`test`, `inc`/`dec`, `neg`/`not`, `lea`, shifts/rotates, `mul`/`imul`,
  `setcc`, `cmov`, `movzx`/`movsx`/`movsxd`, `bswap`, `xchg`, `push`/`pop`); `setcc`/`cmov` use
  arm `cset`/`csel` when the producer covers the condition and branch-free sequences or ctx
  loads otherwise; 8/16-bit ALU forms widen in registers, and 8/16-bit shifts/rotates work on
  the compact low bits of a 32-bit register with truncation after each step. `0x90` and
  multi-byte `0F 1F` NOPs decode.
- Control flow: direct branches/calls become arm `b`; `loop`/`loope`/`loopne` decrement the
  counter and test ZF without clobbering flags (RCX by default, ECX with a 67 prefix);
  `jcxz`/`jrcxz` also tests RCX or ECX by address size; `rep`/`repe`/`repne` string ops use
  ctx-stashed flags; `ret`, `jmp/call reg` and unknown targets load the guest pc into `x16`
  and go through `rt_dispatch`; guest pc 0 is the exit sentinel.
- SIMD: guest `xmm0`–`xmm15` → host `v16`–`v31`; `v0`/`v1` are scratch. Legacy SSE instructions do
  not write EFLAGS. Memory operands use unaligned host loads/stores. Scalar arithmetic (`*ss`/`*sd`)
  and register-to-register `movss`/`movsd` write only the low lane, preserving bits 127:32|64;
  memory-source `movss`/`movsd` loads and `movq xmm,xmm` zero the upper bits as on x86.

### Legacy SIMD subset: SSE, SSE2, SSE3, SSSE3, SSE4.1, plus `popcnt` (implemented)

225 legacy SIMD mnemonics plus `popcnt` (`F3 0F B8 /r`); no VEX/EVEX. Most forms accept an xmm
or a memory source of the width the instruction reads (m8/m16/m32/m64/m128); `movhlps`, `movlhps`
and the three mask moves (`movmskps/movmskpd/pmovmskb`) are register-only.

- Moves: `movups/movupd/movaps/movapd/movdqa/movdqu` loads and stores; `movss/movsd`
  (xmm↔xmm, xmm←m32/m64, m32/m64←xmm); `movd/movq` between xmm and r/m32/64;
  `movq xmm,xmm` and `movq xmm,m64`; `movlps/movhps/movlpd/movhpd` loads and stores;
  `movhlps`, `movlhps`; `movddup`, `movsldup`, `movshdup`; `lddqu`; non-temporal
  `movntps/movntpd/movntdq` stores and `movntdqa` load; `movmskps/movmskpd/pmovmskb`.
- Bitwise: `andps/andpd/pand`, `andnps/andnpd/pandn`, `orps/orpd/por`, `xorps/xorpd/pxor`.
- Packed integer: `paddb/w/d/q`, `psubb/w/d/q`; saturating `paddsb/w`, `paddusb/w`,
  `psubsb/w`, `psubusb/w`; `pminub/pmaxub/pminsw/pmaxsw`; `pavgb/pavgw`; compares
  `pcmpeqb/w/d`, `pcmpgtb/w/d`; SSE4.1 `pminuw/pmaxuw/pminud/pmaxud/pminsb/pminsd/pmaxsb/`
  `pmaxsd`, `pcmpeqq/pcmpgtq`; SSSE3 `phaddw/d/sw`, `phsubw/d/sw`, `psignb/w/d`, `pabsb/w/d`,
  `pmaddubsw`, `pmulhrsw`; `pmaddwd`, `psadbw`, `mpsadbw`, `phminposuw`, `pmullw/pmulhw/`
  `pmulhuw`, `pmuludq`, `pmulld`, `pmuldq`; unpack `punpcklbw/lwd/ldq/lqdq/hbw/hwd/hdq/hqdq`,
  `unpcklps/unpckhps/unpcklpd/`
  `unpckhpd`; pack `packsswb/packssdw/packuswb/packusdw`.
- Shifts: immediate-count `psllw/d/q`, `psrlw/d/q`, `psraw/d`, `pslldq/psrldq`, and the
  variable-count forms `psll*`/`psrl*`/`psra*` (xmm or m128 count, clamped to the lane width).
  Counts ≥ the lane width produce zero (or sign fill for `psrad`/`psraw`).
- Float: `addps/pd/ss/sd`, `subps/pd/ss/sd`, `mulps/pd/ss/sd`, `divps/pd/ss/sd`,
  `sqrtps/pd/ss/sd`, `minps/pd/ss/sd`, `maxps/pd/ss/sd`; SSE3 `addsubps/pd`, `haddps/pd`,
  `hsubps/pd`; SSE4.1 `roundps/pd/ss/sd`, `dpps/dppd` (masked dot products: imm8[7:4] selects
  the products, imm8[3:0] the result lanes).
- Compares: `cmpps/pd/ss/sd` with the eight legacy predicates; `comiss/ucomiss/comisd/`
  `ucomisd` (write ZF/PF/CF to the ctx EFLAGS word, SF=OF=0; NaN sets ZF=PF=CF=1); `ptest`
  (ZF and CF in the ctx word).
- Conversions: `cvtps2pd`, `cvtpd2ps`, `cvtdq2pd`, `cvtdq2ps`, `cvtps2dq`, `cvttps2dq`,
  `cvtpd2dq`, `cvttpd2dq`, `cvtss2sd`, `cvtsd2ss`; `cvtsi2ss/sd` (32/64-bit source);
  `cvtss2si/sd2si` and `cvttss2si/sd2si` (32/64-bit destination, x86 indefinite
  `0x80000000`/`0x8000000000000000` for NaN or out-of-range).
- Shuffle, blend, narrow/widen: `shufps/shufpd`, `pshufd`, `pshufb`, `pshuflw/pshufhw`,
  `palignr`, `insertps`, `extractps`; `blendps/blendpd/pblendw`, `blendvps/blendvpd/pblendvb`
  (mask from `xmm0` as on x86); `pextrb/w/d` and `pinsrb/w/d` (REX.W forms act as
  `pextrq`/`pinsrq`); `pmovsxbw/bd/bq/wd/wq/dq`, `pmovzxbw/bd/bq/wd/wq/dq`.
- `popcnt r32/r64, r/m32/r/m64`: sets ZF from the result, clears the other arithmetic flags,
  and zero-extends a 32-bit destination.

Details: `0F 71/72/73` ignore REX.R for the group opcode extension as x86 does (REX.B still
selects `xmm8`–`xmm15`). `pshuflw`/`pshufhw` take the untouched half from the source register,
not from the destination. `dpps`/`dppd` add the enabled products in the x86 pairwise order
(`(p0+p1)+(p2+p3)` and `p0+p1`) and mask disabled operands before the multiply, so a NaN/Inf in a
masked-off lane contributes +0.0. `mpsadbw` ignores imm8[7:3] (the upper-lane selector is VEX
only). `phminposuw` reads only its source operand and keeps the lowest index on ties. The
no-prefix MMX forms of `movd`/`movq` (`0F 6E`/`0F 7E`) stay a generic `simd` hazard. A raw
function file for the CLI is just the x86-64 bytes of one function ending in `ret`; nothing in
the repository contains game code.

## Status and honest limits

- Hand-written fixtures run end-to-end under qemu or the Unicorn fallback: arithmetic, loops, taken/not-taken signed and
  unsigned branches, `setcc`/`cmov`, `adc`/`sbb` carry chains, shifts with CF, `movsx`, high-byte
  regs, `call`/`ret`/`leave`/`pushf`/`popf`, `rep movsb`, `repne scasb`, moffs/LEA memory
  addressing, and indirect jumps through the pc table — all hand-assembled, no game bytes.
- Hand-written SIMD fixtures also run end-to-end under qemu or the Unicorn fallback: register and memory forms across the
  families listed above, GPR/SIMD moves, scalar conversions (32/64-bit, NaN and out-of-range),
  variable shifts with small and clamped counts, `comiss/ucomiss/comisd/ucomisd` and `ptest` flag
  words, `popcnt` (32/64-bit and memory), upper-lane preservation and partial stores — all
  hand-assembled, expected values from a native x86-64 CPU, no game bytes. The
  `dpps/dppd/mpsadbw/phminposuw` checks are hand-computed from the Intel operation pseudocode.
  On the development PC (no QEMU installed) all 91 tests pass with the built-in Unicorn runner,
  and 282 base differential snippets plus a 1853-case shift/flag/address-size matrix match a
  native x86-64 CPU on results and flags (only the raw stack-address compare of `push rsp; pop`
  is excluded; its relative value is checked separately). QEMU itself was not run on that
  machine. The release exe was built there and checked with `--version`, `--disasm`,
  `--emit-kernel`, its no-QEMU error and `--run` with a stub emulator (from `QEMU_AARCH64` and
  beside the exe); real QEMU was not available, so `--run` under QEMU is exercised by the
  release workflow.
- Known SIMD limits: no MXCSR model (flush-to-zero/denormals, exception masks, default rounding);
  FP arithmetic assumes the arm FPCR round-to-nearest-even default, and `round*` honours the imm8
  rounding selector only. `sqrt*` returns the x86 negative QNaN indefinite
  (`0xFFC00000`/`0xFFF8000000000000`) for negative operands, and `comiss`-style compares follow the
  x86 unordered flags, but other invalid operations (for example `0/0` in `divps`) and NaN
  payload/sign selection are not reproduced, so those NaN results can differ in sign or payload.
  Alignment checks are not modeled: `movaps`/`movdqa`/`movntdqa` accept unaligned addresses
  instead of raising #GP. XMM state across calls to external C/runtime helpers is not wired yet.
- Not covered yet (each is an `unhandled` entry at translate time, not silent wrongness): SIMD/SSE
  outside the subset above — VEX/AVX, `crc32`, `pcmpestri/pcmpestrm/pcmpistri/pcmpistrm`,
  MMX — plus 8/16-bit `adc`/`sbb`/`mul`/`imul`, x87, `rcl`/`rcr`, `std` (DF=1),
  system/privileged insns, `int`/`syscall`, far transfers. Real binaries are x87/SIMD-heavy, so
  coverage on the engine image will be far below the fixture suite until those land —
  `recomp_census.py` is the tool that will measure it.
- The engine image itself is still not in the repository (the exe obtained so far is a packaging
  probe — `docs/boot.md`), so nothing here has run against real code. First real milestone is the
  census over a genuine PE, then a same-behaviour run of a real function under qemu against a
  native x86-64 run.

## Next steps

1. `recomp_census.py` on the real image: instruction histogram, coverage %, hazard list.
2. Broaden SIMD further: VEX/AVX, the remaining AES/PCLMUL/string/CRC instructions, then x87;
   also `std`/RCL-RCR.
3. SEH story: translate `.xdata` prologue ops or run translated code inside a frame the host
   unwinder can walk — needed before C++ `throw` works.
4. arm64 userland runner (Mach-O + `mmap` JIT-free) to replace the qemu harness on Apple silicon.
5. Vulkan backend under MoltenVK on macOS as the first graphics target; Metal backend later.
