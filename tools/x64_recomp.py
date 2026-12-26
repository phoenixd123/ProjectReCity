"""x86-64 to arm64 static recompiler groundwork (the mobile "custom emulator" core).

The PC port runs the game's x86-64 code natively; on Apple silicon that is impossible, so the
mobile path recompiles it ahead of time (docs/mobile.md). This file holds the three pieces later
tools build on:

  * a length-and-operand x86-64 decoder (the first stage of any static recompiler),
  * an arm64 emitter (encodings only, no assembler dependency),
  * a function translator for the integer subset, plus a static aarch64 Linux ELF builder so
    translated code runs under qemu-aarch64 (or arm64 hardware) for verification.

Runtime contract (full version in docs/mobile.md):

  * guest rax..r15 live in fixed host regs: rax..r8 -> x19..x27, r9..r15 -> x9..x15. x28 is the
    context pointer; x18 is never touched (Darwin reserves it). x0-x8, x16, x17, x30 are scratch.
  * guest virtual addresses are host virtual addresses (identity mapping, like the PE loader).
  * x86 flags ride arm NZCV between a flag writer and its consumer when the consumer has exactly
    one reaching producer in the same block; subtract-kind producers keep arm-native C and the
    consumer's condition table compensates. Otherwise the producer stores a canonical x86 flag
    word in ctx (CF normalized there) and the consumer evaluates that. PF/AF are computed from
    ctx.res / ctx.a / ctx.b on demand.
  * every indirect transfer (indirect jmp/call, ret, and any target outside the function) goes
    through rt_dispatch, which maps a guest pc to a translated host pc through a generated table.
    Guest pc 0 is the exit sentinel used by the test runtime.

Standard library only; runs under `python -I` like the other tools.

CLI:
    python -I tools/x64_recomp.py --disasm <file.bin> [--base VA]
    python -I tools/x64_recomp.py --emit-kernel <file.bin> --out <kernel.bin> [--base VA]
    python -I tools/x64_recomp.py --run <file.bin> [--base VA]   (qemu-system-aarch64, else unicorn)
    python -I tools/x64_recomp.py --version

The same CLI ships as the standalone Windows program vice-recomp.exe (scripts/build_vice_exe.py;
see docs/mobile.md). `--run` uses qemu-system-aarch64 when it is installed (QEMU_AARCH64 names the
binary; find_qemu also looks beside the exe and in the default Windows install folder) and
otherwise the optional `unicorn` package when it can be imported. The exe bundles no third-party
emulator, so its `--run` needs QEMU. The rest of this file stays standard library only.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VERSION = "2026.12.26"

# ---------------------------------------------------------------------------
# x86-64 decoder
# ---------------------------------------------------------------------------

REG_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")

CC_NAMES = ("o", "no", "b", "ae", "e", "ne", "be", "a",
            "s", "ns", "p", "np", "l", "ge", "le", "g")

# x86 flags each condition reads. N=SF Z=ZF C=CF V=OF P=PF A=AF.
CC_FLAGS = {
    "o": "V", "no": "V", "b": "C", "ae": "C", "e": "Z", "ne": "Z",
    "be": "CZ", "a": "CZ", "s": "N", "ns": "N", "p": "P", "np": "P",
    "l": "NV", "ge": "NV", "le": "ZNV", "g": "ZNV",
}

FLAG_WRITERS = {
    "add": "NZCVPA", "or": "NZCVPA", "adc": "NZCVPA", "sbb": "NZCVPA",
    "and": "NZCVPA", "sub": "NZCVPA", "xor": "NZCVPA", "cmp": "NZCVPA",
    "test": "NZCVPA", "neg": "NZCVPA",
    "inc": "NZVPA", "dec": "NZVPA",
    "shl": "NZCPV", "shr": "NZCPV", "sar": "NZCPV", "sal": "NZCPV",
    "rol": "CV", "ror": "CV", "rcl": "C", "rcr": "C",
    "imul": "CV", "mul": "CV",
    "bsf": "Z", "bsr": "Z",
    "bt": "C", "bts": "C", "btr": "C", "btc": "C",
    "popcnt": "NZCVPA",
    "cmps": "NZCVPA", "scas": "NZCVPA",
    "sahf": "NZCPA", "popf": "NZCVPA",
    "clc": "C", "stc": "C", "cmc": "C",
}

FLAG_READERS = {
    "adc": "C", "sbb": "C", "rcl": "C", "rcr": "C", "cmc": "C",
    "lahf": "NZCPA", "pushf": "NZCVPA",
}

# producer-kind groupings used by the condition tables
SUB_KIND = {"sub", "cmp", "sbb", "dec", "neg", "cmps", "scas"}
# producers whose arm C already holds the x86-polarity carry/borrow value
# (explicit materialization for shifts/multiplies, register load for popf/sahf)
ADD_KIND = {"add", "adc", "inc", "shl", "sal", "shr", "sar", "rol", "ror",
            "popf", "sahf", "mul", "imul", "clc", "stc", "cmc"}
LOGIC_KIND = {"and", "or", "xor", "test", "popcnt"}

# x86 eflags bit for each flag letter (N=SF, Z=ZF, C=CF, V=OF, P=PF, A=AF)
_EF_BITS = {"C": 0x1, "P": 0x4, "A": 0x10, "Z": 0x40, "N": 0x80, "V": 0x800}
_EF_ALL = 0x8D5


def _flag_mask(flags):
    m = 0
    for f in flags:
        m |= _EF_BITS[f]
    return m


# Instructions whose ARM emission touches NZCV without an arm flag contract.
# They are barriers: no arm-NZCV consumer may read flags across them.
_CLOBBER_ALWAYS = {"comiss", "ucomiss", "comisd", "ucomisd", "ptest",
                   "cvttss2si", "cvttsd2si", "cvtss2si", "cvtsd2si",
                   "sqrtss", "sqrtsd"}
_VAR_SSE_SHIFTS = {"psrlw", "psrld", "psrlq", "psraw", "psrad",
                   "psllw", "pslld", "psllq"}


def _nzcv_clobber(ins):
    if ins.mnem in _CLOBBER_ALWAYS:
        return True
    if ins.mnem in _VAR_SSE_SHIFTS and len(ins.ops) >= 2 and ins.ops[1][0] != "i":
        return True
    return False


def _is_var_shift(ins):
    """x86 GPR shift/rotate with count in CL: leaves flags unchanged when count==0."""
    return ins.kind == "shift" and len(ins.ops) >= 2 and ins.ops[1][0] != "i"

_ALU = ("add", "or", "adc", "sbb", "and", "sub", "xor", "cmp")
_GROUP1 = _ALU
_GROUP2 = ("rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar")
_GROUP3 = ("test", "test", "not", "neg", "mul", "imul", "div", "idiv")
_GROUP4 = ("inc", "dec", None, None, None, None, None, None)
_GROUP5 = ("inc", "dec", "call", "callf", "jmp", "jmpf", "push", None)
_GROUP8 = (None, None, None, None, "bt", "bts", "btr", "btc")
_GROUP15 = ("fxsave", "fxrstor", "ldmxcsr", "stmxcsr", "xsave", "xrstor", "xsaveopt", "fence")

PREFIXES = {0x66, 0x67, 0xF0, 0xF2, 0xF3, 0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65}
SEG_PREFIX = {0x2E: "cs", 0x36: "ss", 0x3E: "ds", 0x26: "es", 0x64: "fs", 0x65: "gs"}

# operand spec letters: E=modrm r/m, G=modrm reg, M=modrm mem, U=modrm xmm-only,
# V=modrm reg xmm, W=modrm r/m xmm, H=vex vvvv, I=imm, J=rel, O=opcode reg,
# A=accumulator, c=CL, 1=const 1, S=segment reg.
PRIMARY = {}
for _i, _m in enumerate(_ALU):
    _b = _i * 8
    PRIMARY[_b + 0] = (_m, "Eb Gb")
    PRIMARY[_b + 1] = (_m, "Ev Gv")
    PRIMARY[_b + 2] = (_m, "Gb Eb")
    PRIMARY[_b + 3] = (_m, "Gv Ev")
    PRIMARY[_b + 4] = (_m, "Ab Ib")
    PRIMARY[_b + 5] = (_m, "Av Iz")
PRIMARY.update({
    0x63: ("movsxd", "Gv Ed"),
    0x68: ("push", "Iz"), 0x69: ("imul", "Gv Ev Iz"), 0x6A: ("push", "Ib"),
    0x6B: ("imul", "Gv Ev Ib"),
    0x6C: ("ins", "sys"), 0x6D: ("ins", "sys"), 0x6E: ("outs", "sys"), 0x6F: ("outs", "sys"),
    0x80: ("grp1", "Eb Ib"), 0x81: ("grp1", "Ev Iz"), 0x83: ("grp1", "Ev Ib"),
    0x84: ("test", "Eb Gb"), 0x85: ("test", "Ev Gv"),
    0x86: ("xchg", "Eb Gb"), 0x87: ("xchg", "Ev Gv"),
    0x88: ("mov", "Eb Gb"), 0x89: ("mov", "Ev Gv"), 0x8A: ("mov", "Gb Eb"), 0x8B: ("mov", "Gv Ev"),
    0x8C: ("movseg", "Ev Sw"), 0x8D: ("lea", "Gv M"), 0x8E: ("movseg", "Sw Ev"),
    0x8F: ("grppop", "Eq"),
    0x98: ("cbtw", ""), 0x99: ("cwtd", ""),
    0x9A: ("callf", "invalid"), 0x9B: ("fwait", ""),
    0x9C: ("pushf", ""), 0x9D: ("popf", ""), 0x9E: ("sahf", ""), 0x9F: ("lahf", ""),
    0xA0: ("mov", "Ab Qb"), 0xA1: ("mov", "Av Qv"), 0xA2: ("mov", "Qb Ab"), 0xA3: ("mov", "Qv Av"),
    0xA4: ("movs", "Zb"), 0xA5: ("movs", "Zv"), 0xA6: ("cmps", "Zb"), 0xA7: ("cmps", "Zv"),
    0xA8: ("test", "Ab Ib"), 0xA9: ("test", "Av Iz"),
    0xAA: ("stos", "Zb"), 0xAB: ("stos", "Zv"), 0xAC: ("lods", "Zb"), 0xAD: ("lods", "Zv"),
    0xAE: ("scas", "Zb"), 0xAF: ("scas", "Zv"),
    0xC0: ("grp2", "Eb Ib"), 0xC1: ("grp2", "Ev Ib"),
    0xC2: ("ret", "Iw"), 0xC3: ("ret", ""),
    0xC6: ("grpmov", "Eb Ib"), 0xC7: ("grpmov", "Ev Iz"),
    0xC8: ("enter", "Iw Ib"), 0xC9: ("leave", ""),
    0xCA: ("retf", "invalid"), 0xCB: ("retf", "invalid"),
    0xCC: ("int3", ""), 0xCD: ("int", "Ib"), 0xCE: ("into", "invalid"), 0xCF: ("iret", ""),
    0xD0: ("grp2", "Eb 1"), 0xD1: ("grp2", "Ev 1"), 0xD2: ("grp2", "Eb c"), 0xD3: ("grp2", "Ev c"),
    0xD4: ("aam", "invalid"), 0xD5: ("aad", "invalid"), 0xD6: ("salc", "invalid"), 0xD7: ("xlat", "sys"),
    0xE0: ("loopne", "Jb"), 0xE1: ("loope", "Jb"), 0xE2: ("loop", "Jb"), 0xE3: ("jcxz", "Jb"),
    0xE4: ("in", "sys"), 0xE5: ("in", "sys"), 0xE6: ("out", "sys"), 0xE7: ("out", "sys"),
    0xE8: ("call", "Jz"), 0xE9: ("jmp", "Jz"), 0xEA: ("jmpf", "invalid"), 0xEB: ("jmp", "Jb"),
    0xEC: ("in", "sys"), 0xED: ("in", "sys"), 0xEE: ("out", "sys"), 0xEF: ("out", "sys"),
    0xF1: ("int1", ""), 0xF4: ("hlt", ""), 0xF5: ("cmc", ""),
    0xF6: ("grp3", "Eb"), 0xF7: ("grp3", "Ev"),
    0xF8: ("clc", ""), 0xF9: ("stc", ""), 0xFA: ("cli", ""), 0xFB: ("sti", ""),
    0xFC: ("cld", ""), 0xFD: ("std", ""),
    0xFE: ("grp4", "Eb"), 0xFF: ("grp5", "Ev"),
})
for _i in range(8):
    PRIMARY[0x50 + _i] = ("push", "Oq")
    PRIMARY[0x58 + _i] = ("pop", "Oq")
    PRIMARY[0xB0 + _i] = ("mov", "Ob Ib")
    PRIMARY[0xB8 + _i] = ("mov", "Ov Iv")
for _i in range(16):
    PRIMARY[0x70 + _i] = ("jcc", "Jb")
PRIMARY[0x90] = ("nop", "")
for _i in range(1, 8):
    PRIMARY[0x90 + _i] = ("xchg", "Oq Oq")
for _i in range(8):
    PRIMARY[0xD8 + _i] = ("x87", "E")

OF = {
    0x05: ("syscall", "sys"), 0x07: ("sysret", "sys"), 0x0B: ("ud2", ""),
    0x0D: ("nop", "Ev"), 0x1E: ("endbr", "Eb"), 0x1F: ("nop", "Ev"),
    0x31: ("rdtsc", "sys"), 0x32: ("rdmsr", "sys"), 0x33: ("rdpmc", "sys"),
    0x34: ("sysenter", "sys"), 0x35: ("sysexit", "sys"),
    0xA0: ("pushseg", "fs"), 0xA1: ("popseg", "fs"), 0xA8: ("pushseg", "gs"), 0xA9: ("popseg", "gs"),
    0xA2: ("cpuid", "sys"),
    0xA3: ("bt", "Ev Gv"), 0xAB: ("bts", "Ev Gv"), 0xB3: ("btr", "Ev Gv"), 0xBB: ("btc", "Ev Gv"),
    0xAF: ("imul", "Gv Ev"), 0xBC: ("bsf", "Gv Ev"), 0xBD: ("bsr", "Gv Ev"),
    0xB0: ("cmpxchg", "Eb Gb"), 0xB1: ("cmpxchg", "Ev Gv"),
    0xB8: ("popcnt_jmpe", "Gv Ev"), 0xB9: ("ud1", "Ev"), 0xBA: ("grp8", "Ev Ib"),
    0xB6: ("movzx", "Gv Eb"), 0xB7: ("movzx", "Gv Ew"),
    0xBE: ("movsx", "Gv Eb"), 0xBF: ("movsx", "Gv Ew"),
    0xC0: ("xadd", "Eb Gb"), 0xC1: ("xadd", "Ev Gv"),
    0xC3: ("movnti", "Ev Gv"),
    0xAE: ("grp15", "E"),
    0x77: ("emms", ""),
    0x06: ("clts", "sys"), 0x09: ("wbinvd", "sys"),
    0x18: ("nop", "Ev"), 0x19: ("nop", "Ev"), 0x1A: ("nop", "Ev"), 0x1B: ("nop", "Ev"),
    0x1C: ("nop", "Ev"), 0x1D: ("nop", "Ev"),
    0x78: ("sse", "Ev Ib"), 0x79: ("sse", "Ev"),
}
for _i in range(16):
    OF[0x80 + _i] = ("jcc", "Jz")
    OF[0x90 + _i] = ("setcc", "Eb")
    OF[0x40 + _i] = ("cmov", "Gv Ev")
for _i in range(8):
    OF[0xC8 + _i] = ("bswap", "Ov")

_OF_SIMD_IMM8 = {0x70, 0x71, 0x72, 0x73, 0xC2, 0xC4, 0xC5, 0xC6}
_OF_SIMD_NORM = (list(range(0x10, 0x18)) + list(range(0x28, 0x30)) + [0x50] +
                 list(range(0x51, 0x6E)) + [0x6E, 0x6F, 0x74, 0x75, 0x76, 0x7E, 0x7F, 0xD6] +
                 list(range(0xD1, 0xD6)) + list(range(0xD8, 0xE0)) + list(range(0xE0, 0xE6)) +
                 list(range(0xE8, 0xF0)) + list(range(0xF1, 0xF7)) + list(range(0xF8, 0xFF)))
for _op in _OF_SIMD_NORM:
    OF.setdefault(_op, ("simd", "V W"))
for _op in _OF_SIMD_IMM8:
    OF[_op] = ("simd", "V W Ib")
OF[0x6E] = ("simd", "V W")   # no mandatory prefix: MMX movd, kept as a generic SIMD hazard
OF[0x7E] = ("simd", "V W")

_VEX_IMM8_MAP1 = {0x70, 0x71, 0x72, 0x73, 0xC2, 0xC4, 0xC5, 0xC6}

# Legacy SSE/SSE2 subset (no VEX/EVEX). Key is (secondary opcode, mandatory prefix), where
# F3/F2 take precedence over 66. Only instructions the translator implements are listed;
# every other 0F opcode stays the generic "simd" hazard.
# Forms: VW/WV = xmm, xmm/m128 (dst,src or dst,src); SS/SD = xmm, xmm/m32|m64;
# ST/DT = xmm/m32|m64, xmm; VD/DV/VQ/QV = xmm and r/m32|64; VW64/WV64 = xmm, xmm/m64;
# VWI = xmm, xmm/m128, imm8; VSHI = shift group (xmm, imm8).
_SSE_FORMS = {
    (0x10, ""): ("movups", "VW"), (0x10, "66"): ("movupd", "VW"),
    (0x10, "f3"): ("movss", "SS"), (0x10, "f2"): ("movsd", "SD"),
    (0x11, ""): ("movups", "WV"), (0x11, "66"): ("movupd", "WV"),
    (0x11, "f3"): ("movss", "ST"), (0x11, "f2"): ("movsd", "DT"),
    (0x28, ""): ("movaps", "VW"), (0x28, "66"): ("movapd", "VW"),
    (0x29, ""): ("movaps", "WV"), (0x29, "66"): ("movapd", "WV"),
    (0x6F, "66"): ("movdqa", "VW"), (0x6F, "f3"): ("movdqu", "VW"),
    (0x7F, "66"): ("movdqa", "WV"), (0x7F, "f3"): ("movdqu", "WV"),
    (0xD6, "66"): ("movq", "WV64"),
    (0x70, "66"): ("pshufd", "VWI"),
    (0x54, ""): ("andps", "VW"), (0x54, "66"): ("andpd", "VW"),
    (0x55, ""): ("andnps", "VW"), (0x55, "66"): ("andnpd", "VW"),
    (0x56, ""): ("orps", "VW"), (0x56, "66"): ("orpd", "VW"),
    (0x57, ""): ("xorps", "VW"), (0x57, "66"): ("xorpd", "VW"),
    (0xDB, "66"): ("pand", "VW"), (0xDF, "66"): ("pandn", "VW"),
    (0xEB, "66"): ("por", "VW"), (0xEF, "66"): ("pxor", "VW"),
    (0x64, "66"): ("pcmpgtb", "VW"), (0x65, "66"): ("pcmpgtw", "VW"),
    (0x66, "66"): ("pcmpgtd", "VW"),
    (0x74, "66"): ("pcmpeqb", "VW"), (0x75, "66"): ("pcmpeqw", "VW"),
    (0x76, "66"): ("pcmpeqd", "VW"),
    (0xFC, "66"): ("paddb", "VW"), (0xFD, "66"): ("paddw", "VW"),
    (0xFE, "66"): ("paddd", "VW"), (0xD4, "66"): ("paddq", "VW"),
    (0xF8, "66"): ("psubb", "VW"), (0xF9, "66"): ("psubw", "VW"),
    (0xFA, "66"): ("psubd", "VW"), (0xFB, "66"): ("psubq", "VW"),
    (0xEC, "66"): ("paddsb", "VW"), (0xED, "66"): ("paddsw", "VW"),
    (0xDC, "66"): ("paddusb", "VW"), (0xDD, "66"): ("paddusw", "VW"),
    (0xE8, "66"): ("psubsb", "VW"), (0xE9, "66"): ("psubsw", "VW"),
    (0xD8, "66"): ("psubusb", "VW"), (0xD9, "66"): ("psubusw", "VW"),
    (0xDA, "66"): ("pminub", "VW"), (0xDE, "66"): ("pmaxub", "VW"),
    (0xEA, "66"): ("pminsw", "VW"), (0xEE, "66"): ("pmaxsw", "VW"),
    (0xE0, "66"): ("pavgb", "VW"), (0xE3, "66"): ("pavgw", "VW"),
    # SSE/SSE2/SSE3 extras in the 0F map
    (0x14, ""): ("unpcklps", "VW"), (0x14, "66"): ("unpcklpd", "VW"),
    (0x15, ""): ("unpckhps", "VW"), (0x15, "66"): ("unpckhpd", "VW"),
    (0x12, ""): ("movlps", "VM64"), (0x12, "66"): ("movlpd", "VM64"),
    (0x12, "f2"): ("movddup", "VW64"), (0x12, "f3"): ("movsldup", "VW"),
    (0x16, ""): ("movhps", "VM64"), (0x16, "66"): ("movhpd", "VM64"),
    (0x16, "f3"): ("movshdup", "VW"),
    (0x13, ""): ("movlps", "M64V"), (0x13, "66"): ("movlpd", "M64V"),
    (0x17, ""): ("movhps", "M64V"), (0x17, "66"): ("movhpd", "M64V"),
    (0x50, ""): ("movmskps", "GMV"), (0x50, "66"): ("movmskpd", "GMV"),
    (0xD7, "66"): ("pmovmskb", "GMV"),
    (0x2B, ""): ("movntps", "WV"), (0x2B, "66"): ("movntpd", "WV"),
    (0xE7, "66"): ("movntdq", "WV"), (0xF0, "f2"): ("lddqu", "VW"),
    (0x2E, ""): ("ucomiss", "SS"), (0x2E, "66"): ("ucomisd", "SD"),
    (0x2F, ""): ("comiss", "SS"), (0x2F, "66"): ("comisd", "SD"),
    (0xC2, ""): ("cmpps", "VWI"), (0xC2, "66"): ("cmppd", "VWI"),
    (0xC2, "f3"): ("cmpss", "SSI"), (0xC2, "f2"): ("cmpsd", "SDI"),
    (0xC6, ""): ("shufps", "VWI"), (0xC6, "66"): ("shufpd", "VWI"),
    (0x70, "f2"): ("pshuflw", "VWI"), (0x70, "f3"): ("pshufhw", "VWI"),
    (0xC4, "66"): ("pinsrw", "VEI"), (0xC5, "66"): ("pextrw", "GMI"),
    (0x5A, ""): ("cvtps2pd", "VW64"), (0x5A, "66"): ("cvtpd2ps", "VW"),
    (0x5A, "f3"): ("cvtss2sd", "SS"), (0x5A, "f2"): ("cvtsd2ss", "SD"),
    (0x5B, ""): ("cvtdq2ps", "VW"), (0x5B, "66"): ("cvtps2dq", "VW"),
    (0x5B, "f3"): ("cvttps2dq", "VW"),
    (0xE6, "f3"): ("cvtdq2pd", "VW64"), (0xE6, "f2"): ("cvtpd2dq", "VW"),
    (0xE6, "66"): ("cvttpd2dq", "VW"),
    (0x2A, "f3"): ("cvtsi2ss", "VI"), (0x2A, "f2"): ("cvtsi2sd", "VI"),
    (0x2C, "f3"): ("cvttss2si", "TS"), (0x2C, "f2"): ("cvttsd2si", "TD"),
    (0x2D, "f3"): ("cvtss2si", "TS"), (0x2D, "f2"): ("cvtsd2si", "TD"),
    (0x5D, ""): ("minps", "VW"), (0x5D, "66"): ("minpd", "VW"),
    (0x5D, "f3"): ("minss", "SS"), (0x5D, "f2"): ("minsd", "SD"),
    (0x5F, ""): ("maxps", "VW"), (0x5F, "66"): ("maxpd", "VW"),
    (0x5F, "f3"): ("maxss", "SS"), (0x5F, "f2"): ("maxsd", "SD"),
    (0xD0, "66"): ("addsubpd", "VW"), (0xD0, "f2"): ("addsubps", "VW"),
    (0x7C, "66"): ("haddpd", "VW"), (0x7C, "f2"): ("haddps", "VW"),
    (0x7D, "66"): ("hsubpd", "VW"), (0x7D, "f2"): ("hsubps", "VW"),
    # SSE2 unpack/pack/multiply ops
    (0x60, "66"): ("punpcklbw", "VW"), (0x61, "66"): ("punpcklwd", "VW"),
    (0x62, "66"): ("punpckldq", "VW"), (0x68, "66"): ("punpckhbw", "VW"),
    (0x69, "66"): ("punpckhwd", "VW"), (0x6A, "66"): ("punpckhdq", "VW"),
    (0x6C, "66"): ("punpcklqdq", "VW"), (0x6D, "66"): ("punpckhqdq", "VW"),
    (0x63, "66"): ("packsswb", "VW"), (0x67, "66"): ("packuswb", "VW"),
    (0x6B, "66"): ("packssdw", "VW"), (0xD5, "66"): ("pmullw", "VW"),
    (0xE4, "66"): ("pmulhuw", "VW"), (0xE5, "66"): ("pmulhw", "VW"),
    (0xF4, "66"): ("pmuludq", "VW"), (0xF5, "66"): ("pmaddwd", "VW"),
    (0xF6, "66"): ("psadbw", "VW"),
    # variable-count shifts
    (0xD1, "66"): ("psrlw", "VW"), (0xD2, "66"): ("psrld", "VW"),
    (0xD3, "66"): ("psrlq", "VW"), (0xE1, "66"): ("psraw", "VW"),
    (0xE2, "66"): ("psrad", "VW"), (0xF1, "66"): ("psllw", "VW"),
    (0xF2, "66"): ("pslld", "VW"), (0xF3, "66"): ("psllq", "VW"),
}
for _op, _stem in ((0x58, "add"), (0x5C, "sub"), (0x59, "mul"), (0x5E, "div")):
    _SSE_FORMS[(_op, "")] = (_stem + "ps", "VW")
    _SSE_FORMS[(_op, "66")] = (_stem + "pd", "VW")
    _SSE_FORMS[(_op, "f3")] = (_stem + "ss", "SS")
    _SSE_FORMS[(_op, "f2")] = (_stem + "sd", "SD")
_SSE_FORMS[(0x51, "")] = ("sqrtps", "VW")
_SSE_FORMS[(0x51, "66")] = ("sqrtpd", "VW")
_SSE_FORMS[(0x51, "f3")] = ("sqrtss", "SS")
_SSE_FORMS[(0x51, "f2")] = ("sqrtsd", "SD")

# 66 0F 38 map (SSSE3 / SSE4.1) and 66 0F 3A map (imm8 forms).
_SSE_FORMS_38 = {
    0x00: ("pshufb", "VW"), 0x01: ("phaddw", "VW"), 0x02: ("phaddd", "VW"),
    0x03: ("phaddsw", "VW"), 0x04: ("pmaddubsw", "VW"), 0x05: ("phsubw", "VW"),
    0x06: ("phsubd", "VW"), 0x07: ("phsubsw", "VW"), 0x08: ("psignb", "VW"),
    0x09: ("psignw", "VW"), 0x0A: ("psignd", "VW"), 0x0B: ("pmulhrsw", "VW"),
    0x10: ("pblendvb", "VW"), 0x14: ("blendvps", "VW"), 0x15: ("blendvpd", "VW"),
    0x17: ("ptest", "VW"), 0x1C: ("pabsb", "VW"), 0x1D: ("pabsw", "VW"),
    0x1E: ("pabsd", "VW"),
    0x20: ("pmovsxbw", "VW64"), 0x21: ("pmovsxbd", "SS"), 0x22: ("pmovsxbq", "VM16"),
    0x23: ("pmovsxwd", "VW64"), 0x24: ("pmovsxwq", "SS"), 0x25: ("pmovsxdq", "VW64"),
    0x28: ("pmuldq", "VW"), 0x29: ("pcmpeqq", "VW"), 0x2A: ("movntdqa", "VW"),
    0x2B: ("packusdw", "VW"),
    0x30: ("pmovzxbw", "VW64"), 0x31: ("pmovzxbd", "SS"), 0x32: ("pmovzxbq", "VM16"),
    0x33: ("pmovzxwd", "VW64"), 0x34: ("pmovzxwq", "SS"), 0x35: ("pmovzxdq", "VW64"),
    0x37: ("pcmpgtq", "VW"),
    0x38: ("pminsb", "VW"), 0x39: ("pminsd", "VW"), 0x3A: ("pminuw", "VW"),
    0x3B: ("pminud", "VW"), 0x3C: ("pmaxsb", "VW"), 0x3D: ("pmaxsd", "VW"),
    0x3E: ("pmaxuw", "VW"), 0x3F: ("pmaxud", "VW"), 0x40: ("pmulld", "VW"),
    0x41: ("phminposuw", "VW"),
}
_SSE_FORMS_3A = {
    0x40: ("dpps", "VWI"), 0x41: ("dppd", "VWI"), 0x42: ("mpsadbw", "VWI"),
    0x08: ("roundps", "VWI"), 0x09: ("roundpd", "VWI"), 0x0A: ("roundss", "SSI"),
    0x0B: ("roundsd", "SDI"), 0x0C: ("blendps", "VWI"), 0x0D: ("blendpd", "VWI"),
    0x0E: ("pblendw", "VWI"), 0x0F: ("palignr", "VWII"),
    0x14: ("pextrb", "RVI"), 0x15: ("pextrw", "RWII"), 0x16: ("pextrd", "RDX"),
    0x17: ("extractps", "RFI"), 0x20: ("pinsrb", "VEI8"), 0x21: ("insertps", "SSI"),
    0x22: ("pinsrd", "VEIX"),
}

# 66 0F 71/72/73 group shifts: ModRM.reg selects the operation; ModRM.rm is the xmm destination.
_SSE_SHIFT_GROUP = {
    0x71: {2: "psrlw", 4: "psraw", 6: "psllw"},
    0x72: {2: "psrld", 4: "psrad", 6: "pslld"},
    0x73: {2: "psrlq", 3: "psrldq", 6: "psllq", 7: "pslldq"},
}
SIMD_LEGACY_MNEMONICS = frozenset(
    [m for m, _ in _SSE_FORMS.values()] + [m for m, _ in _SSE_FORMS_38.values()]
    + [m for m, _ in _SSE_FORMS_3A.values()]
    + ["movd", "movq", "movhlps", "movlhps"]
    + [m for g in _SSE_SHIFT_GROUP.values() for m in g.values()])
# SIMD instructions that write x86 flags (not part of the arm-NZCV contract).
SIMD_FLAG_MNEMONICS = {"comiss": "NZCVPA", "ucomiss": "NZCVPA", "comisd": "NZCVPA",
                       "ucomisd": "NZCVPA", "ptest": "NZCVPA"}


def _sse_prefix(opsize, rep):
    if rep == "f3":
        return "f3"
    if rep == "f2":
        return "f2"
    return "66" if opsize else ""


def _legacy_sse_spec(op, pfx, rexw):
    if op == 0x6E and pfx == "66":
        return ("movq", "VQ") if rexw else ("movd", "VD")
    if op == 0x7E and pfx == "66":
        return ("movq", "QV") if rexw else ("movd", "DV")
    if op == 0x7E and pfx == "f3":
        return ("movq", "VW64")
    return _SSE_FORMS.get((op, pfx))


class Insn:
    __slots__ = ("addr", "size", "mnem", "ops", "kind", "cc", "flags_w", "flags_r",
                 "rep", "lock", "seg", "opsize", "rexw", "has_rex", "strsize",
                 "addrsize", "unknown", "error")

    def __init__(self):
        self.addr = 0
        self.size = 0
        self.mnem = "?"
        self.ops = ()
        self.kind = "misc"
        self.cc = None
        self.flags_w = ""
        self.flags_r = ""
        self.rep = ""
        self.lock = False
        self.seg = None
        self.opsize = 0
        self.rexw = 0
        self.has_rex = False
        self.strsize = 0
        self.addrsize = 0
        self.unknown = False
        self.error = None

    def __repr__(self):
        return f"{self.addr:#x}: {self.mnem} " + " ".join(_fmt_op(o) for o in self.ops)


def _fmt_op(o):
    if o[0] == "v":
        return f"xmm{o[1]}"
    if o[0] == "r":
        name = REG_NAMES[o[1]] + (".hi8" if len(o) > 3 and o[3] else "")
        return f"{name}/{o[2]}"
    if o[0] == "i":
        return f"{o[1]:#x}"
    if o[0] == "a":
        return f"->{o[1]:#x}"
    if o[0] == "m":
        m = o[1]
        base = "rip" if m["rip"] else (REG_NAMES[m["base"]] if m["base"] is not None else "")
        idx = "" if m["index"] is None else "+" + REG_NAMES[m["index"]] + f"*{1 << m['scale']}"
        return f"[{base}{idx}{m['disp']:+x}]/{m['size']}"
    return str(o)


class DecodeError(Exception):
    pass


def _vsize(opsize, rexw):
    if opsize:
        return 2
    return 8 if rexw else 4


def _size_of(letter, opsize, rexw):
    return {"b": 1, "w": 2, "d": 4, "q": 8,
            "v": _vsize(opsize, rexw),
            "z": 2 if opsize else 4}.get(letter, 0)


def _read_imm(buf, pos, end, n, signed=True):
    if pos + n > end:
        raise DecodeError("truncated imm")
    fmt = {1: "<b" if signed else "<B", 2: "<h" if signed else "<H",
           4: "<i" if signed else "<I", 8: "<q" if signed else "<Q"}[n]
    return struct.unpack_from(fmt, buf, pos)[0], pos + n


def _modrm(buf, pos, end, rex_r, rex_x, rex_b, has_rex):
    if pos >= end:
        raise DecodeError("truncated modrm")
    modrm = buf[pos]
    pos += 1
    mod, reg, rm = modrm >> 6, (modrm >> 3) & 7, modrm & 7
    reg_field = reg | (rex_r << 3)
    mem = {"base": None, "index": None, "scale": 0, "disp": 0, "rip": False,
           "size": 0, "seg": None, "abs": None}
    rm_reg = None
    if mod == 3:
        rm_reg = rm | (rex_b << 3)
    else:
        need_disp32 = False
        if rm == 4:
            if pos >= end:
                raise DecodeError("truncated sib")
            sib = buf[pos]
            pos += 1
            mem["scale"], idx, bas = sib >> 6, (sib >> 3) & 7, sib & 7
            idx_ext = idx | (rex_x << 3)
            if idx_ext != 4:
                mem["index"] = idx_ext
            if bas == 5 and mod == 0:
                need_disp32 = True
            else:
                mem["base"] = bas | (rex_b << 3)
        elif rm == 5 and mod == 0:
            mem["rip"] = True
            need_disp32 = True
        else:
            mem["base"] = rm | (rex_b << 3)
        if mod == 1:
            if pos + 1 > end:
                raise DecodeError("truncated disp8")
            mem["disp"] = struct.unpack_from("<b", buf, pos)[0]
            pos += 1
        elif mod == 2 or need_disp32:
            if pos + 4 > end:
                raise DecodeError("truncated disp32")
            mem["disp"] = struct.unpack_from("<i", buf, pos)[0]
            pos += 4

    def make(size):
        if rm_reg is not None:
            if size == 1 and not has_rex and 4 <= rm_reg <= 7:
                return ("r", rm_reg - 4, 1, True)
            return ("r", rm_reg, size)
        m = dict(mem)
        m["size"] = size
        return ("m", m)

    return reg_field, make, pos, mod


def _finish(buf, pos, end, ins, start, mnem, opspec, state, addr, opcode_byte):
    """opspec-driven operand parse. state = dict(opsize, rexw, rex bits, has_rex, vex)."""
    opsize, rexw = state["opsize"], state["rexw"]
    rexr, rexx, rexb = state["rexr"], state["rexx"], state["rexb"]
    has_rex, vex = state["has_rex"], state["vex"]

    has_modrm = opspec and any(t[0] in "EGMUW" for t in opspec.split())
    reg_field, rm_make = 0, None
    if has_modrm:
        reg_field, rm_make, pos, _ = _modrm(buf, pos, end, rexr, rexx, rexb, has_rex)

    ops = []
    for tok in opspec.split() if opspec else ():
        t, s = tok[0], tok[1] if len(tok) > 1 else ""
        if t == "G":
            hi8 = s == "b" and not has_rex and 4 <= reg_field <= 7
            ops.append(("r", reg_field - 4 if hi8 else reg_field,
                        _size_of(s, opsize, rexw), hi8))
        elif t in "EMUW":
            ops.append(rm_make(_size_of(s, opsize, rexw)))
        elif t == "H":
            ops.append(("r", vex["vvvv"] if vex else 0, 16))
        elif t == "O":
            r = (opcode_byte & 7) | (rexb << 3)
            hi8 = s == "b" and not has_rex and 4 <= r <= 7
            ops.append(("r", r - 4 if hi8 else r, _size_of(s, opsize, rexw), hi8))
        elif t == "I":
            n = _size_of(s, opsize, rexw)
            n = min(n, 4) if s == "z" else n
            v, pos = _read_imm(buf, pos, end, n, s != "v")
            ops.append(("i", v, _size_of(s, opsize, rexw) or n))
        elif t == "J":
            n = 1 if s == "b" else 4
            v, pos = _read_imm(buf, pos, end, n, True)
            ops.append(("a", addr + pos + v, 0))
        elif t == "A":
            ops.append(("r", 0, _size_of(s, opsize, rexw)))
        elif t == "c":
            ops.append(("r", 1, 1))
        elif t == "1":
            ops.append(("i", 1, 1))
        elif t == "S":
            ops.append(("seg", reg_field, 0))
        elif t == "Q":
            v, pos = _read_imm(buf, pos, end, 8, signed=False)
            ops.append(("m", {"base": None, "index": None, "scale": 0, "disp": 0,
                              "rip": False, "size": _size_of(s, opsize, rexw),
                              "seg": ins.seg, "abs": v, "moffs": True}))
        elif t == "Z":
            ins.strsize = _size_of(s, opsize, rexw)

    ins.mnem = mnem
    ins.ops = tuple(ops)
    ins.size = pos - start
    for o in ins.ops:
        if o[0] == "m" and o[1]["rip"]:
            o[1]["abs"] = ins.addr + ins.size + o[1]["disp"]
    _classify(ins, mnem, opcode_byte & 0xF, state)
    return ins


def _classify(ins, mnem, cc_index, state):
    if mnem in SIMD_LEGACY_MNEMONICS:
        ins.kind = "simd"
        ins.flags_w = SIMD_FLAG_MNEMONICS.get(mnem, "")
        return
    cc = cc_index
    if mnem == "jcc":
        ins.kind, ins.cc = "branch", CC_NAMES[cc]
        ins.flags_r = CC_FLAGS[ins.cc]
    elif mnem == "jmp":
        ins.kind, ins.cc = "branch", "al"
    elif mnem == "call":
        ins.kind = "call"
    elif mnem == "ret":
        ins.kind = "ret"
    elif mnem == "setcc":
        ins.kind, ins.cc = "cc", CC_NAMES[cc]
        ins.flags_r = CC_FLAGS[ins.cc]
    elif mnem == "cmov":
        ins.kind, ins.cc = "cc", CC_NAMES[cc]
        ins.flags_r = CC_FLAGS[ins.cc]
    elif mnem in ("loop", "loope", "loopne", "jcxz"):
        ins.kind, ins.cc = "branch", mnem
        ins.flags_r = "Z" if mnem in ("loope", "loopne") else ""
    elif mnem in ("movs", "stos", "lods", "scas", "cmps"):
        ins.kind = "str"
        if mnem in ("cmps", "scas"):
            ins.flags_w = "NZCVPA"
    elif mnem in _ALU or mnem in ("neg", "test"):
        ins.kind = "alu"
        ins.flags_w = FLAG_WRITERS[mnem]
        ins.flags_r = FLAG_READERS.get(mnem, "")
    elif mnem in ("inc", "dec"):
        ins.kind = "alu"
        ins.flags_w = FLAG_WRITERS[mnem]
    elif mnem in ("shl", "shr", "sar", "sal", "rol", "ror", "rcl", "rcr"):
        ins.kind = "shift"
        ins.flags_w = FLAG_WRITERS[mnem]
        ins.flags_r = FLAG_READERS.get(mnem, "")
        if len(ins.ops) >= 2 and ins.ops[1][0] == "i":
            # a shift by a statically zero masked count is a pure no-op on value and flags
            op0 = ins.ops[0]
            sz = op0[2] if op0[0] == "r" else (op0[1].get("size") or 0)
            if sz and (ins.ops[1][1] & (0x3F if sz == 8 else 0x1F)) == 0:
                ins.flags_w = ""
    elif mnem in ("imul", "mul", "div", "idiv"):
        ins.kind = "mul"
        ins.flags_w = FLAG_WRITERS.get(mnem, "")
    elif mnem in ("mov", "movzx", "movsx", "movsxd", "movnti"):
        ins.kind = "mov"
    elif mnem == "lea":
        ins.kind = "lea"
    elif mnem in ("push", "pushseg", "pushf"):
        ins.kind = "push"
        ins.flags_r = FLAG_READERS.get(mnem, "")
    elif mnem in ("pop", "popseg", "popf"):
        ins.kind = "pop"
        ins.flags_w = "NZCVPA" if mnem == "popf" else ""
    elif mnem in ("xchg", "cmpxchg", "xadd"):
        ins.kind = "xchg"
        if mnem != "xchg":
            ins.flags_w = "NZCVPA"
            ins.flags_r = "NZCVPA"
    elif mnem in ("cbtw", "cwtd"):
        ins.kind = "conv"
    elif mnem == "bswap":
        ins.kind = "misc"
    elif mnem in ("bsf", "bsr", "popcnt"):
        ins.kind = "alu"
        ins.flags_w = FLAG_WRITERS.get(mnem, "")
    elif mnem in ("bt", "bts", "btr", "btc"):
        ins.kind = "bt"
        ins.flags_w = "C"
        ins.flags_r = "C" if mnem != "bt" else ""
    elif mnem in ("nop", "endbr", "fwait", "emms"):
        ins.kind = "nop"
        if mnem == "nop" and ins.rep == "f3":
            ins.mnem = "pause"
    elif mnem in ("clc", "stc", "cmc"):
        ins.kind = "alu"
        ins.flags_w = "C"
        ins.flags_r = "C" if mnem == "cmc" else ""
    elif mnem in ("cld", "std"):
        ins.kind = "df"
    elif mnem in ("lahf", "sahf"):
        ins.kind = "alu"
        if mnem == "sahf":
            ins.flags_w = "NZCPA"
        else:
            ins.flags_r = "NZCPA"
    elif mnem == "x87":
        ins.kind = "x87"
    elif mnem in ("simd", "sse"):
        ins.kind = "simd"
    elif mnem in ("ud1", "ud2", "int3"):
        ins.kind = "trap"
    elif mnem == "leave":
        ins.kind = "leave"
    elif mnem == "not":
        ins.kind = "alu"
    else:
        ins.kind = "sys"


def decode_one(buf, pos, end, addr):
    """Decode one instruction at buf[pos:end], guest addr `addr`. Never reads past end."""
    ins = Insn()
    ins.addr = addr + pos
    start = pos
    opsize = addrsize = 0
    rep = ""
    seg = None
    lock = False
    while pos < end and buf[pos] in PREFIXES:
        b = buf[pos]
        if b == 0x66:
            opsize = 1
        elif b == 0x67:
            addrsize = 1
        elif b == 0xF0:
            lock = True
        elif b == 0xF2:
            rep = "f2"
        elif b == 0xF3:
            rep = "f3"
        else:
            seg = SEG_PREFIX[b]
        pos += 1
    if pos >= end:
        raise DecodeError("truncated prefixes")

    vex = None
    b0 = buf[pos]
    if b0 == 0x62 and pos + 3 < end:
        p0, p1, p2 = buf[pos + 1], buf[pos + 2], buf[pos + 3]
        if p1 & 0x04:
            vex = {"evex": True, "map": p0 & 0x1F,
                   "r": (~p0 >> 7) & 1, "x": (~p0 >> 6) & 1, "b": (~p0 >> 5) & 1,
                   "w": (p1 >> 7) & 1, "vvvv": (~p1 >> 3) & 0xF, "pp": p1 & 3}
            pos += 4
            b0 = buf[pos]
    elif b0 in (0xC4, 0xC5) and pos + 1 < end:
        if b0 == 0xC5:
            b1 = buf[pos + 1]
            vex = {"evex": False, "map": 1, "r": (~b1 >> 7) & 1, "x": 1, "b": 1,
                   "w": 0, "vvvv": (~b1 >> 3) & 0xF, "pp": b1 & 3}
            pos += 2
        else:
            b1, b2 = buf[pos + 1], buf[pos + 2]
            vex = {"evex": False, "map": b1 & 0x1F, "r": (~b1 >> 7) & 1,
                   "x": (~b1 >> 6) & 1, "b": (~b1 >> 5) & 1,
                   "w": (b2 >> 7) & 1, "vvvv": (~b2 >> 3) & 0xF, "pp": b2 & 3}
            pos += 3
        b0 = buf[pos]

    rex = 0
    has_rex = False
    if vex is None and 0x40 <= b0 <= 0x4F and pos + 1 <= end:
        rex = b0
        has_rex = True
        pos += 1
        if pos >= end:
            raise DecodeError("truncated after rex")
        b0 = buf[pos]
    rexw, rexr, rexx, rexb = (rex >> 3) & 1, (rex >> 2) & 1, (rex >> 1) & 1, rex & 1

    ins.rep, ins.lock, ins.seg, ins.opsize = rep, lock, seg, opsize
    ins.rexw, ins.has_rex = rexw, has_rex
    ins.addrsize = addrsize

    state = {"opsize": opsize, "rexw": rexw, "rexr": rexr, "rexx": rexx, "rexb": rexb,
             "has_rex": has_rex, "vex": vex}

    op = b0
    pos += 1
    opcode_byte = op

    if vex is not None:
        omap = vex["map"]
        if omap == 1:
            spec = ("simd", "V W Ib") if op in _VEX_IMM8_MAP1 else ("simd", "V W")
        elif omap == 2:
            spec = ("simd", "V W")
        elif omap == 3:
            spec = ("simd", "V W Ib")
        else:
            ins.unknown, ins.mnem = True, f"vexmap{omap}"
            ins.size = pos - start
            return ins
        return _finish(buf, pos, end, ins, start, f"v{op:02x}", spec[1], state, addr, opcode_byte)

    if op == 0x0F:
        if pos >= end:
            raise DecodeError("truncated 0F map")
        op = buf[pos]
        pos += 1
        opcode_byte = op
        if op == 0x38:
            if pos >= end:
                raise DecodeError("truncated 0F38")
            opcode_byte = buf[pos]
            pos += 1
            if _sse_prefix(opsize, rep) == "66" and opcode_byte in _SSE_FORMS_38:
                mnem, form = _SSE_FORMS_38[opcode_byte]
                return _finish_simd(buf, pos, end, ins, start, mnem, form,
                                    state, addr, opcode_byte)
            spec = ("simd", "V W")
        elif op == 0x3A:
            if pos >= end:
                raise DecodeError("truncated 0F3A")
            opcode_byte = buf[pos]
            pos += 1
            if _sse_prefix(opsize, rep) == "66" and opcode_byte in _SSE_FORMS_3A:
                mnem, form = _SSE_FORMS_3A[opcode_byte]
                return _finish_simd(buf, pos, end, ins, start, mnem, form,
                                    state, addr, opcode_byte)
            spec = ("simd", "V W Ib")
        else:
            pfx = _sse_prefix(opsize, rep)
            if op == 0xB8 and rep == "f3" and not opsize:
                return _finish(buf, pos, end, ins, start, "popcnt", "Gv Ev",
                               state, addr, opcode_byte)
            if op in _SSE_SHIFT_GROUP and pfx == "66":
                return _finish_simd(buf, pos, end, ins, start, "pshift", "VSHI",
                                    state, addr, opcode_byte)
            sse = _legacy_sse_spec(op, pfx, rexw)
            if sse is not None:
                return _finish_simd(buf, pos, end, ins, start, sse[0], sse[1],
                                    state, addr, opcode_byte)
            spec = OF.get(op)
            if spec is None:
                ins.unknown, ins.mnem = True, f"op0f_{op:02x}"
                ins.size = pos - start
                return ins
        mnem, opspec = spec
    else:
        spec = PRIMARY.get(op)
        if spec is None:
            ins.unknown, ins.mnem = True, f"op_{op:02x}"
            ins.size = pos - start
            return ins
        mnem, opspec = spec
        if op == 0x90:
            if rexb:
                mnem, opspec = "xchg", "Oq Oq"
            else:
                mnem, opspec = ("pause" if rep == "f3" else "nop"), ""

    if mnem == "invalid" or opspec in ("invalid", "sys"):
        pass  # still decoded below so operands/length are right where known
    if mnem in ("grp1", "grp2", "grp3", "grp4", "grp5", "grp8", "grppop", "grpmov", "grp15"):
        return _finish_group(buf, pos, end, ins, start, mnem, opspec, state, addr, opcode_byte)
    if mnem in ("invalid",):
        ins.mnem, ins.kind, ins.error = "invalid", "invalid", "invalid opcode"
        ins.size = pos - start
        return ins
    return _finish(buf, pos, end, ins, start, mnem, opspec, state, addr, opcode_byte)


def _finish_simd(buf, pos, end, ins, start, mnem, form, state, addr, opcode_byte):
    """Parse one legacy SSE/SSE2 instruction after its 0F opcode."""
    reg_field, rm_make, pos, mod = _modrm(buf, pos, end, state["rexr"], state["rexx"],
                                          state["rexb"], state["has_rex"])

    def vreg(n, size=16):
        return ("v", n, size)

    def wreg(size):
        op = rm_make(size)
        if op[0] == "r":
            return ("v", op[1], size)
        return op

    if form == "VSHI":
        table = _SSE_SHIFT_GROUP[opcode_byte]
        reg7 = reg_field & 7        # REX.R is ignored for 0F 71/72/73 opcode extensions
        if mod == 3 and reg7 in table:
            mnem = table[reg7]
        else:
            mnem = "simd"           # invalid group extension: keep it as an unhandled hazard
        ops = [wreg(16)]
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops.append(("i", imm, 1))
    elif form == "VW":
        ops = [vreg(reg_field), wreg(16)]
    elif form == "WV":
        ops = [wreg(16), vreg(reg_field)]
    elif form == "SS":
        ops = [vreg(reg_field), wreg(4)]
    elif form == "SD":
        ops = [vreg(reg_field), wreg(8)]
    elif form == "ST":
        ops = [wreg(4), vreg(reg_field)]
    elif form == "DT":
        ops = [wreg(8), vreg(reg_field)]
    elif form == "VD":
        ops = [vreg(reg_field), rm_make(4)]
    elif form == "DV":
        ops = [rm_make(4), vreg(reg_field)]
    elif form == "VQ":
        ops = [vreg(reg_field), rm_make(8)]
    elif form == "QV":
        ops = [rm_make(8), vreg(reg_field)]
    elif form == "VW64":
        ops = [vreg(reg_field), wreg(8)]
    elif form == "WV64":
        ops = [wreg(8), vreg(reg_field)]
    elif form == "VWI":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), wreg(16), ("i", imm, 1)]
    elif form == "VWII":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), wreg(16), ("i", imm, 1)]
    elif form == "VM64":
        op = wreg(8)
        if op[0] == "v":
            # register form of 0F 12 / 0F 16 (no 66 prefix) is movhlps / movlhps
            if mnem == "movlps":
                mnem, ops = "movhlps", [vreg(reg_field), vreg(op[1])]
            elif mnem == "movhps":
                mnem, ops = "movlhps", [vreg(reg_field), vreg(op[1])]
            else:
                mnem, ops = "simd", [vreg(reg_field), op]
        else:
            ops = [vreg(reg_field), op]
    elif form == "M64V":
        op = wreg(8)
        if op[0] == "v":
            mnem, ops = "simd", [op, vreg(reg_field)]
        else:
            ops = [op, vreg(reg_field)]
    elif form == "GMV":
        op = wreg(16)
        if op[0] != "v":
            mnem, ops = "simd", [("r", reg_field, 4), op]
        else:
            ops = [("r", reg_field, 4), op]
    elif form in ("SSI", "SDI"):
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), wreg(8 if form == "SDI" else 4), ("i", imm, 1)]
    elif form == "GMI":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [("r", reg_field, 4), wreg(16), ("i", imm, 1)]
        if ops[1][0] != "v":
            mnem = "simd"
    elif form == "VEI":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), rm_make(2), ("i", imm, 1)]
    elif form == "VEI8":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), rm_make(1), ("i", imm, 1)]
    elif form == "VEIX":
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        ops = [vreg(reg_field), rm_make(8 if state["rexw"] else 4), ("i", imm, 1)]
    elif form == "VM16":
        ops = [vreg(reg_field), wreg(2)]
    elif form == "VI":
        ops = [vreg(reg_field), rm_make(8 if state["rexw"] else 4)]
    elif form in ("TS", "TD"):
        ops = [("r", reg_field, 8 if state["rexw"] else 4), wreg(8 if form == "TD" else 4)]
    elif form in ("RVI", "RWII", "RDX", "RFI"):
        imm, pos = _read_imm(buf, pos, end, 1, signed=False)
        if form == "RVI":
            dm = rm_make(1)
        elif form == "RWII":
            dm = rm_make(2)
        elif form == "RFI":
            dm = rm_make(4)
        else:
            dm = rm_make(8 if state["rexw"] else 4)
        ops = [dm, vreg(reg_field), ("i", imm, 1)]
    else:
        raise DecodeError(f"bad SSE form {form}")
    ins.mnem = mnem
    ins.ops = tuple(ops)
    ins.size = pos - start
    for o in ins.ops:
        if o[0] == "m" and o[1]["rip"]:
            o[1]["abs"] = ins.addr + ins.size + o[1]["disp"]
    _classify(ins, mnem, 0, state)
    return ins


def _finish_group(buf, pos, end, ins, start, group, opspec, state, addr, opcode_byte):
    reg_field, rm_make, pos, mod = _modrm(buf, pos, end, state["rexr"], state["rexx"],
                                          state["rexb"], state["has_rex"])
    reg7 = reg_field & 7
    if group == "grp1":
        mnem, spec = _GROUP1[reg7], opspec
    elif group == "grp2":
        mnem, spec = _GROUP2[reg7], opspec
    elif group == "grp3":
        mnem = _GROUP3[reg7]
        if reg7 < 2:
            spec = opspec + (" Ib" if opspec.endswith("b") else " Iz")
        else:
            spec = opspec
    elif group == "grp4":
        mnem, spec = _GROUP4[reg7], opspec
        if mnem is None:
            ins.unknown, ins.mnem, ins.size = True, f"grp4_{reg7}", pos - start
            return ins
    elif group == "grp5":
        mnem = _GROUP5[reg7]
        spec = "Eq" if mnem in ("push", "call", "jmp") else opspec
        if mnem in ("callf", "jmpf"):
            ins.mnem, ins.kind, ins.error, ins.size = mnem, "invalid", "far transfer", pos - start
            return ins
        if mnem is None:
            ins.unknown, ins.mnem, ins.size = True, f"grp5_{reg7}", pos - start
            return ins
    elif group == "grp8":
        mnem, spec = _GROUP8[reg7], opspec
        if mnem is None:
            ins.unknown, ins.mnem, ins.size = True, f"grp8_{reg7}", pos - start
            return ins
    elif group == "grp15":
        mnem, spec = ("fence" if mod == 3 else _GROUP15[reg7]), ""
        ins.mnem, ins.size = mnem, pos - start
        ins.kind = "nop" if mnem in ("fence", "xsaveopt") else "sys"
        return ins
    elif group == "grppop":
        if reg7 != 0:
            ins.unknown, ins.mnem, ins.size = True, f"grp1a_{reg7}", pos - start
            return ins
        mnem, spec = "pop", "Eq"
    elif group == "grpmov":
        if reg7 != 0:
            ins.unknown, ins.mnem, ins.size = True, f"grp11_{reg7}", pos - start
            return ins
        mnem, spec = "mov", opspec
    else:
        raise DecodeError(group)

    ops = []
    for tok in spec.split() if spec else ():
        t, s = tok[0], tok[1] if len(tok) > 1 else ""
        if t == "G":
            hi8 = s == "b" and not state["has_rex"] and 4 <= reg_field <= 7
            ops.append(("r", reg_field - 4 if hi8 else reg_field,
                        _size_of(s, state["opsize"], state["rexw"]), hi8))
        elif t in "EMUW":
            ops.append(rm_make(_size_of(s, state["opsize"], state["rexw"])))
        elif t == "I":
            n = _size_of(s, state["opsize"], state["rexw"])
            n = min(n, 4) if s in "zv" else n
            v, pos = _read_imm(buf, pos, end, n, s != "v")
            ops.append(("i", v, _size_of(s, state["opsize"], state["rexw"]) or n))
        elif t == "J":
            n = 1 if s == "b" else 4
            v, pos = _read_imm(buf, pos, end, n, True)
            ops.append(("a", addr + pos + v, 0))
        elif t == "A":
            ops.append(("r", 0, _size_of(s, state["opsize"], state["rexw"])))
        elif t == "c":
            ops.append(("r", 1, 1))
        elif t == "1":
            ops.append(("i", 1, 1))
        elif t == "S":
            ops.append(("seg", reg_field, 0))
    ins.mnem = mnem
    ins.ops = tuple(ops)
    ins.size = pos - start
    for o in ins.ops:
        if o[0] == "m" and o[1]["rip"]:
            o[1]["abs"] = ins.addr + ins.size + o[1]["disp"]
    _classify(ins, mnem, opcode_byte & 0xF, state)
    return ins


def disasm(buf, base=0):
    """Yield Insn objects linearly. An undecodable byte yields an Insn with unknown/error set and
    decoding continues from the next byte."""
    pos = 0
    end = len(buf)
    while pos < end:
        try:
            ins = decode_one(buf, pos, end, base)
        except DecodeError as e:
            ins = Insn()
            ins.addr = base + pos
            ins.size = max(1, end - pos)
            ins.mnem = "db"
            ins.error = str(e)
            ins.unknown = True
            yield ins
            return
        yield ins
        pos += max(ins.size, 1)


# ---------------------------------------------------------------------------
# arm64 emitter
# ---------------------------------------------------------------------------

COND = {"eq": 0, "ne": 1, "cs": 2, "cc": 3, "mi": 4, "pl": 5, "vs": 6, "vc": 7,
        "hi": 8, "ls": 9, "ge": 10, "lt": 11, "gt": 12, "le": 13, "al": 14}
INV_COND = {v: k for k, v in COND.items()}
INV = {"eq": "ne", "ne": "eq", "cs": "cc", "cc": "cs", "mi": "pl", "pl": "mi",
       "vs": "vc", "vc": "vs", "hi": "ls", "ls": "hi", "ge": "lt", "lt": "ge",
       "gt": "le", "le": "gt", "al": "al"}
NEON_SHAPE = {"16b": 0, "8h": 1, "4s": 2, "2d": 3, "8b": 0, "4h": 1, "2s": 2}
NEON_ESIZE = {"16b": 8, "8h": 16, "4s": 32, "2d": 64, "8b": 8, "4h": 16, "2s": 32}


def _bitmask_imm(value, width):
    v = value & ((1 << width) - 1)
    if v == 0 or v == (1 << width) - 1:
        return None
    for e in (2, 4, 8, 16, 32, width):
        if width % e:
            continue
        pat = v & ((1 << e) - 1)
        rep = 0
        for i in range(width // e):
            rep |= pat << (i * e)
        if rep != v:
            continue
        ones = bin(pat).count("1")
        if ones == 0 or ones == e:
            continue
        rot = -1
        p = pat
        for r in range(e):
            if p == (1 << ones) - 1:
                rot = r
                break
            p = ((p >> 1) | (p << (e - 1))) & ((1 << e) - 1)
        if rot < 0:
            continue
        n = 1 if e == 64 else 0
        imms = (((-e) << 1) | (ones - 1)) & 0x3F
        immr = (-rot) & (e - 1)
        return n, immr, imms
    return None


class Asm:
    """arm64 machine-code emitter with labels."""

    def __init__(self):
        self.words = []
        self.labels = {}
        self.fixups = []  # (word_index, kind, label)

    def tell(self):
        return len(self.words) * 4

    def emit(self, w):
        self.words.append(w & 0xFFFFFFFF)

    def label(self, name):
        self.labels[name] = self.tell()

    def b(self, label):
        self.fixups.append((len(self.words), "b26", label))
        self.emit(0x14000000)

    def bl(self, label):
        self.fixups.append((len(self.words), "b26", label))
        self.emit(0x94000000)

    def bcond(self, cond, label):
        self.fixups.append((len(self.words), "cond19", label))
        self.emit(0x54000000 | COND[cond])

    def cbz(self, rt, label, sf=1):
        self.fixups.append((len(self.words), "cb19", label))
        self.emit(0x34000000 | (sf << 31) | rt)

    def cbnz(self, rt, label, sf=1):
        self.fixups.append((len(self.words), "cb19", label))
        self.emit(0x35000000 | (sf << 31) | rt)

    def tbz(self, rt, bit, label):
        self.fixups.append((len(self.words), "tb14", label))
        self.emit(0x36000000 | ((bit & 0x20) << 26) | ((bit & 0x1F) << 19) | rt)

    def tbnz(self, rt, bit, label):
        self.fixups.append((len(self.words), "tb14", label))
        self.emit(0x37000000 | ((bit & 0x20) << 26) | ((bit & 0x1F) << 19) | rt)

    def br(self, rn):
        self.emit(0xD61F0000 | rn << 5)

    def blr(self, rn):
        self.emit(0xD63F0000 | rn << 5)

    def ret(self, rn=30):
        self.emit(0xD65F0000 | rn << 5)

    def finalize(self, base=0):
        for idx, kind, lbl in self.fixups:
            tgt = self.labels[lbl]
            here = idx * 4
            if kind == "b26":
                imm = (tgt - here) >> 2
                assert -(1 << 25) <= imm < (1 << 25), f"b out of range to {lbl}"
                self.words[idx] |= imm & 0x03FFFFFF
            elif kind in ("cond19", "cb19"):
                imm = (tgt - here) >> 2
                assert -(1 << 18) <= imm < (1 << 18)
                self.words[idx] |= (imm & 0x7FFFF) << 5
            elif kind == "tb14":
                imm = (tgt - here) >> 2
                assert -(1 << 13) <= imm < (1 << 13)
                self.words[idx] |= (imm & 0x3FFF) << 5
        return b"".join(struct.pack("<I", w) for w in self.words)

    # moves
    def movz(self, rd, imm, hw=0, sf=1):
        self.emit((0xD2800000 if sf else 0x52800000) | hw << 21 | (imm & 0xFFFF) << 5 | rd)

    def movn(self, rd, imm, hw=0, sf=1):
        self.emit((0x92800000 if sf else 0x12800000) | hw << 21 | (imm & 0xFFFF) << 5 | rd)

    def movk(self, rd, imm, hw=0, sf=1):
        self.emit((0xF2800000 if sf else 0x72800000) | hw << 21 | (imm & 0xFFFF) << 5 | rd)

    def li(self, rd, val, pad4=False):
        """Materialize a 64-bit constant. pad4 pads to exactly 4 words with nops (for patching)."""
        v = val & 0xFFFFFFFFFFFFFFFF
        chunks = [(v >> (16 * i)) & 0xFFFF for i in range(4)]
        nz = [i for i in range(4) if chunks[i] != 0]
        nzc = [i for i in range(4) if chunks[i] != 0xFFFF]
        start = len(self.words)
        if not nz:
            self.movz(rd, 0)
        elif len(nzc) < len(nz):
            if not nzc:
                self.movn(rd, 0)
            else:
                self.movn(rd, chunks[nzc[0]] ^ 0xFFFF, nzc[0])
                for i in nzc[1:]:
                    self.movk(rd, chunks[i], i)
        else:
            self.movz(rd, chunks[nz[0]], nz[0])
            for i in nz[1:]:
                self.movk(rd, chunks[i], i)
        while pad4 and len(self.words) - start < 4:
            self.nop()

    def mov(self, rd, rn, sf=1):
        self.emit((0xAA0003E0 if sf else 0x2A0003E0) | rn << 16 | rd)

    def mvn(self, rd, rn, sf=1):
        self.emit((0xAA2003E0 if sf else 0x2A2003E0) | rn << 16 | rd)

    # data processing, immediate forms
    def _dp_imm(self, base, rd, rn, imm, sf):
        if imm < 0:
            imm = -imm
            base ^= 0x40000000
        if imm % 4096 == 0 and 0 < imm // 4096 < 4096:
            self.emit((base if sf else base - 0x80000000) | 1 << 22 | (imm // 4096) << 10 | rn << 5 | rd)
            return
        assert 0 <= imm < 4096, f"dp imm {imm}"
        self.emit((base if sf else base - 0x80000000) | imm << 10 | rn << 5 | rd)

    def add(self, rd, rn, imm, sf=1):
        self._dp_imm(0x91000000, rd, rn, imm, sf)

    def adds(self, rd, rn, imm, sf=1):
        self._dp_imm(0xB1000000, rd, rn, imm, sf)

    def sub(self, rd, rn, imm, sf=1):
        self._dp_imm(0xD1000000, rd, rn, imm, sf)

    def subs(self, rd, rn, imm, sf=1):
        self._dp_imm(0xF1000000, rd, rn, imm, sf)

    def cmp(self, rn, imm, sf=1):
        self.subs(31, rn, imm, sf)

    def _dp_reg(self, base, rd, rn, rm, shift, imm6, sf):
        self.emit((base if sf else base - 0x80000000) | shift << 22 | rm << 16 | imm6 << 10 | rn << 5 | rd)

    def add_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._dp_reg(0x8B000000, rd, rn, rm, shift, imm6, sf)

    def adds_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._dp_reg(0xAB000000, rd, rn, rm, shift, imm6, sf)

    def sub_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._dp_reg(0xCB000000, rd, rn, rm, shift, imm6, sf)

    def subs_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._dp_reg(0xEB000000, rd, rn, rm, shift, imm6, sf)

    def cmp_r(self, rn, rm, sf=1, shift=0, imm6=0):
        self._dp_reg(0xEB000000, 31, rn, rm, shift, imm6, sf)

    def adcs(self, rd, rn, rm, sf=1):
        self.emit((0xBA000000 if sf else 0x3A000000) | rm << 16 | rn << 5 | rd)

    def sbcs(self, rd, rn, rm, sf=1):
        self.emit((0xFA000000 if sf else 0x7A000000) | rm << 16 | rn << 5 | rd)

    def _log_reg(self, base, rd, rn, rm, shift, imm6, sf):
        self.emit((base if sf else base - 0x80000000) | shift << 22 | rm << 16 | imm6 << 10 | rn << 5 | rd)

    def and_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0x8A000000, rd, rn, rm, shift, imm6, sf)

    def bic_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0x8A200000, rd, rn, rm, shift, imm6, sf)

    def orr_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0xAA000000, rd, rn, rm, shift, imm6, sf)

    def eor_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0xCA000000, rd, rn, rm, shift, imm6, sf)

    def eor_shift(self, rd, rn, rm, shift, imm6, sf=1):
        self._log_reg(0xCA000000, rd, rn, rm, shift, imm6, sf)

    def ands_r(self, rd, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0xEA000000, rd, rn, rm, shift, imm6, sf)

    def tst_r(self, rn, rm, sf=1, shift=0, imm6=0):
        self._log_reg(0xEA000000, 31, rn, rm, shift, imm6, sf)

    def _log_imm(self, base, rd, rn, val, sf):
        enc = _bitmask_imm(val, 64 if sf else 32)
        assert enc is not None, f"{val:#x} not a bitmask imm"
        n, immr, imms = enc
        self.emit((base if sf else base - 0x80000000) | n << 22 | immr << 16 | imms << 10 | rn << 5 | rd)

    def and_i(self, rd, rn, val, sf=1):
        self._log_imm(0x92000000, rd, rn, val, sf)

    def orr_i(self, rd, rn, val, sf=1):
        self._log_imm(0xB2000000, rd, rn, val, sf)

    def eor_i(self, rd, rn, val, sf=1):
        self._log_imm(0xD2000000, rd, rn, val, sf)

    def tst_i(self, rn, val, sf=1):
        self._log_imm(0xF2000000, 31, rn, val, sf)

    # bitfield
    def _bfm(self, base, rd, rn, immr, imms, sf):
        # bit22 (N) must equal sf for BFM-family ops; base carries N=1 (64-bit form)
        self.emit((base if sf else base - 0x80400000) | immr << 16 | imms << 10 | rn << 5 | rd)

    def ubfm(self, rd, rn, immr, imms, sf=1):
        self._bfm(0xD3400000, rd, rn, immr, imms, sf)

    def sbfm(self, rd, rn, immr, imms, sf=1):
        self._bfm(0x93400000, rd, rn, immr, imms, sf)

    def bfm(self, rd, rn, immr, imms, sf=1):
        self._bfm(0xB3400000, rd, rn, immr, imms, sf)

    def bfi(self, rd, rn, lsb, width):
        self.bfm(rd, rn, (-lsb) & 63, width - 1)

    def ubfx(self, rd, rn, lsb, width, sf=1):
        self.ubfm(rd, rn, lsb, lsb + width - 1, sf)

    def sbfx(self, rd, rn, lsb, width, sf=1):
        self.sbfm(rd, rn, lsb, lsb + width - 1, sf)

    def lsl(self, rd, rn, sh, sf=1):
        w = 64 if sf else 32
        self.ubfm(rd, rn, (-sh) % w, w - 1 - sh, sf)

    def lsr(self, rd, rn, sh, sf=1):
        self.ubfm(rd, rn, sh, w := (64 if sf else 32) - 1, sf)

    def asr(self, rd, rn, sh, sf=1):
        self.sbfm(rd, rn, sh, (64 if sf else 32) - 1, sf)

    def uxtb(self, rd, rn):
        self.ubfm(rd, rn, 0, 7, 0)

    def uxth(self, rd, rn):
        self.ubfm(rd, rn, 0, 15, 0)

    def sxtb(self, rd, rn, sf=1):
        self.sbfm(rd, rn, 0, 7, sf)

    def sxth(self, rd, rn, sf=1):
        self.sbfm(rd, rn, 0, 15, sf)

    def sxtw(self, rd, rn):
        self.sbfm(rd, rn, 0, 31, 1)

    def extr(self, rd, rn, rm, lsb, sf=1):
        self.emit((0x93C00000 if sf else 0x13800000) | rm << 16 | lsb << 10 | rn << 5 | rd)

    def ror(self, rd, rn, sh, sf=1):
        self.extr(rd, rn, rn, sh, sf)

    def lslv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC02000 if sf else 0x1AC02000) | rm << 16 | rn << 5 | rd)

    def lsrv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC02400 if sf else 0x1AC02400) | rm << 16 | rn << 5 | rd)

    def asrv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC02800 if sf else 0x1AC02800) | rm << 16 | rn << 5 | rd)

    def rorv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC02C00 if sf else 0x1AC02C00) | rm << 16 | rn << 5 | rd)

    # multiply/divide
    def madd(self, rd, rn, rm, ra, sf=1):
        self.emit((0x9B000000 if sf else 0x1B000000) | rm << 16 | ra << 10 | rn << 5 | rd)

    def msub(self, rd, rn, rm, ra, sf=1):
        self.emit((0x9B008000 if sf else 0x1B008000) | rm << 16 | ra << 10 | rn << 5 | rd)

    def mul(self, rd, rn, rm, sf=1):
        self.madd(rd, rn, rm, 31, sf)

    def umaddl(self, rd, rn, rm, ra):
        self.emit(0x9BA00000 | rm << 16 | ra << 10 | rn << 5 | rd)

    def smaddl(self, rd, rn, rm, ra):
        self.emit(0x9B200000 | rm << 16 | ra << 10 | rn << 5 | rd)

    def smulh(self, rd, rn, rm):
        self.emit(0x9B407C00 | rm << 16 | rn << 5 | rd)

    def umulh(self, rd, rn, rm):
        self.emit(0x9BC07C00 | rm << 16 | rn << 5 | rd)

    def sdiv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC00C00 if sf else 0x1AC00C00) | rm << 16 | rn << 5 | rd)

    def udiv(self, rd, rn, rm, sf=1):
        self.emit((0x9AC00800 if sf else 0x1AC00800) | rm << 16 | rn << 5 | rd)

    # loads/stores
    def ldr(self, rt, rn, off=0, size=8, signed=False, target_sf=1):
        if signed:
            base = {1: 0x39800000 if target_sf else 0x39C00000,
                    2: 0x79800000 if target_sf else 0x79C00000,
                    4: 0xB9800000}[size]
        else:
            base = {1: 0x39400000, 2: 0x79400000, 4: 0xB9400000, 8: 0xF9400000}[size]
        assert 0 <= off < 4096 * size and off % size == 0
        self.emit(base | (off // size) << 10 | rn << 5 | rt)

    def str(self, rt, rn, off=0, size=8):
        base = {1: 0x39000000, 2: 0x79000000, 4: 0xB9000000, 8: 0xF9000000}[size]
        assert 0 <= off < 4096 * size and off % size == 0
        self.emit(base | (off // size) << 10 | rn << 5 | rt)

    def ldur(self, rt, rn, off, size=8):
        base = {1: 0x38400000, 2: 0x78400000, 4: 0xB8400000, 8: 0xF8400000}[size]
        assert -256 <= off <= 255
        self.emit(base | (off & 0x1FF) << 12 | rn << 5 | rt)

    def stur(self, rt, rn, off, size=8):
        base = {1: 0x38000000, 2: 0x78000000, 4: 0xB8000000, 8: 0xF8000000}[size]
        assert -256 <= off <= 255
        self.emit(base | (off & 0x1FF) << 12 | rn << 5 | rt)

    def ldr_post(self, rt, rn, off, size=8):
        base = {1: 0x38400400, 2: 0x78400400, 4: 0xB8400400, 8: 0xF8400400}[size]
        assert -256 <= off <= 255
        self.emit(base | (off & 0x1FF) << 12 | rn << 5 | rt)

    def str_pre(self, rt, rn, off, size=8):
        base = {1: 0x38000C00, 2: 0x78000C00, 4: 0xB8000C00, 8: 0xF8000C00}[size]
        assert -256 <= off <= 255
        self.emit(base | (off & 0x1FF) << 12 | rn << 5 | rt)

    # conditional select
    def _csel(self, base, rd, rn, rm, cond, sf):
        self.emit((base if sf else base - 0x80000000) | rm << 16 | COND[cond] << 12 | rn << 5 | rd)

    def csel(self, rd, rn, rm, cond, sf=1):
        self._csel(0x9A800000, rd, rn, rm, cond, sf)

    def csinc(self, rd, rn, rm, cond, sf=1):
        self._csel(0x9A800400, rd, rn, rm, cond, sf)

    def csinv(self, rd, rn, rm, cond, sf=1):
        self._csel(0x9A808000, rd, rn, rm, cond, sf)

    def cset(self, rd, cond, sf=1):
        self.csinc(rd, 31, 31, INV[cond], sf)

    def csetm(self, rd, cond, sf=1):
        self.csinv(rd, 31, 31, INV[cond], sf)

    # system
    def nop(self):
        self.emit(0xD503201F)

    def brk(self, imm=0):
        self.emit(0xD4200000 | (imm & 0xFFFF) << 5)

    def svc(self, imm=0):
        self.emit(0xD4000001 | (imm & 0xFFFF) << 5)

    def mrs_nzcv(self, rt):
        self.emit(0xD53B4200 | rt)

    def msr_nzcv(self, rt):
        self.emit(0xD51B4200 | rt)

    def msr_cpacr_el1(self, rt):
        self.emit(0xD5181040 | rt)

    def mrs_sctlr_el1(self, rt):
        self.emit(0xD5381000 | rt)

    def msr_sctlr_el1(self, rt):
        self.emit(0xD5181000 | rt)

    def isb(self):
        self.emit(0xD5033FDF)

    def rev(self, rd, rn, sf=1):
        self.emit((0xDAC00C00 if sf else 0x5AC00800) | rn << 5 | rd)

    # SIMD / floating point (128-bit vector registers v0-v31; size is bytes: 4, 8 or 16)
    def ldr_v(self, rt, rn, off=0, size=16):
        base = {1: 0x3D400000, 2: 0x7D400000, 4: 0xBD400000, 8: 0xFD400000, 16: 0x3DC00000}[size]
        assert 0 <= off < 4096 * size and off % size == 0
        self.emit(base | (off // size) << 10 | rn << 5 | rt)

    def str_v(self, rt, rn, off=0, size=16):
        base = {1: 0x3D000000, 2: 0x7D000000, 4: 0xBD000000, 8: 0xFD000000, 16: 0x3D800000}[size]
        assert 0 <= off < 4096 * size and off % size == 0
        self.emit(base | (off // size) << 10 | rn << 5 | rt)

    def _neon_three(self, base, rd, rn, rm, shape):
        self.emit(base | NEON_SHAPE[shape] << 22 | rm << 16 | rn << 5 | rd)

    def neon_add(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E208400, rd, rn, rm, shape)

    def neon_sub(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E208400, rd, rn, rm, shape)

    def neon_sqadd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E200C00, rd, rn, rm, shape)

    def neon_uqadd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E200C00, rd, rn, rm, shape)

    def neon_sqsub(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E202C00, rd, rn, rm, shape)

    def neon_uqsub(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E202C00, rd, rn, rm, shape)

    def neon_cmeq(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E208C00, rd, rn, rm, shape)

    def neon_cmgt(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E203400, rd, rn, rm, shape)

    def neon_umin(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E206C00, rd, rn, rm, shape)

    def neon_umax(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E206400, rd, rn, rm, shape)

    def neon_smin(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E206C00, rd, rn, rm, shape)

    def neon_smax(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E206400, rd, rn, rm, shape)

    def neon_urhadd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E201400, rd, rn, rm, shape)

    def neon_and(self, rd, rn, rm):
        self.emit(0x4E201C00 | rm << 16 | rn << 5 | rd)

    def neon_bic(self, rd, rn, rm):
        self.emit(0x4E601C00 | rm << 16 | rn << 5 | rd)

    def neon_orr(self, rd, rn, rm):
        self.emit(0x4EA01C00 | rm << 16 | rn << 5 | rd)

    def neon_eor(self, rd, rn, rm):
        self.emit(0x6E201C00 | rm << 16 | rn << 5 | rd)

    def neon_mov(self, rd, rn):
        self.neon_orr(rd, rn, rn)

    def _fp_v(self, base, rd, rn, rm, dbl):
        self.emit(base | (0x400000 if dbl else 0) | rm << 16 | rn << 5 | rd)

    def fadd_v(self, rd, rn, rm, dbl=False):
        self._fp_v(0x4E20D400, rd, rn, rm, dbl)

    def fsub_v(self, rd, rn, rm, dbl=False):
        self._fp_v(0x4EA0D400, rd, rn, rm, dbl)

    def fmul_v(self, rd, rn, rm, dbl=False):
        self._fp_v(0x6E20DC00, rd, rn, rm, dbl)

    def fdiv_v(self, rd, rn, rm, dbl=False):
        self._fp_v(0x6E20FC00, rd, rn, rm, dbl)

    def fsqrt_v(self, rd, rn, dbl=False):
        self.emit((0x6EE1F800 if dbl else 0x6EA1F800) | rn << 5 | rd)

    # Scalar FP writes clear the upper bits of the vector register; callers that need x86
    # legacy pass-through use ins_elem to put the low lane back into the destination.
    def _fp_s(self, base, rd, rn, rm, dbl):
        self.emit(base | (0x400000 if dbl else 0) | rm << 16 | rn << 5 | rd)

    def fadd_s(self, rd, rn, rm, dbl=False):
        self._fp_s(0x1E202800, rd, rn, rm, dbl)

    def fsub_s(self, rd, rn, rm, dbl=False):
        self._fp_s(0x1E203800, rd, rn, rm, dbl)

    def fmul_s(self, rd, rn, rm, dbl=False):
        self._fp_s(0x1E200800, rd, rn, rm, dbl)

    def fdiv_s(self, rd, rn, rm, dbl=False):
        self._fp_s(0x1E201800, rd, rn, rm, dbl)

    def fsqrt_s(self, rd, rn, dbl=False):
        self.emit((0x1E61C000 if dbl else 0x1E21C000) | rn << 5 | rd)

    def fmov_d(self, rd, rn):
        self.emit(0x1E604000 | rn << 5 | rd)

    def fmov_s_from_w(self, rd, rn):
        self.emit(0x1E270000 | rn << 5 | rd)

    def fmov_d_from_x(self, rd, rn):
        self.emit(0x9E670000 | rn << 5 | rd)

    def fmov_w_from_s(self, rd, rn):
        self.emit(0x1E260000 | rn << 5 | rd)

    def fmov_x_from_d(self, rd, rn):
        self.emit(0x9E660000 | rn << 5 | rd)

    def movi_zero(self, rd):
        self.emit(0x4F00E400 | rd)

    def movi_b(self, rd, imm):
        """MOVI vD.16b, #imm (byte immediate)."""
        self.emit(0x4F00E400 | (imm & 0xFF) << 5 | rd)

    def ins_gpr_d(self, rd, rn, lane=0):
        self.emit(0x4E001C00 | (((lane << 4) | 8) << 16) | rn << 5 | rd)

    def ins_elem(self, rd, rn, size=4, dst_lane=0, src_lane=0):
        """INS (element): copy one lane between vector registers, keeping the other lanes."""
        src_shift = {1: 0, 2: 1, 4: 2, 8: 3}[size]
        dst_shift = src_shift + 1
        tag = size
        assert 0 <= dst_lane < (16 >> src_shift) and 0 <= src_lane < (16 >> src_shift)
        d5 = (dst_lane << dst_shift) | tag
        s4 = (src_lane << src_shift) & 0xF
        self.emit(0x6E000400 | d5 << 16 | s4 << 11 | rn << 5 | rd)

    def neon_ushr(self, rd, rn, sh, shape):
        esize = NEON_ESIZE[shape]
        assert 1 <= sh <= esize
        self.emit(0x6F000400 | (2 * esize - sh) << 16 | rn << 5 | rd)

    def neon_sshr(self, rd, rn, sh, shape):
        esize = NEON_ESIZE[shape]
        assert 1 <= sh <= esize
        self.emit(0x4F000400 | (2 * esize - sh) << 16 | rn << 5 | rd)

    def neon_shl(self, rd, rn, sh, shape):
        esize = NEON_ESIZE[shape]
        assert 1 <= sh < esize
        self.emit(0x4F005400 | (esize + sh) << 16 | rn << 5 | rd)

    def ext(self, rd, rn, rm, imm):
        assert 0 <= imm <= 15
        self.emit(0x6E000000 | rm << 16 | imm << 11 | rn << 5 | rd)

    def tbl(self, rd, rn, rm):
        """TBL vD.16b, {vN.16b}, vM.16b: byte-wise lookup in one 16-byte table."""
        self.emit(0x4E000000 | rm << 16 | rn << 5 | rd)

    # -- extended NEON encoders (SSE3/SSSE3/SSE4.1 support) --
    def neon_mul(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E209C00, rd, rn, rm, shape)

    def neon_mla(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E209400, rd, rn, rm, shape)

    def neon_mls(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E209400, rd, rn, rm, shape)

    def neon_addp(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E20BC00, rd, rn, rm, shape)

    def neon_smaxp(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E20A400, rd, rn, rm, shape)

    def neon_sminp(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E20AC00, rd, rn, rm, shape)

    def neon_umaxp(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E20A400, rd, rn, rm, shape)

    def neon_uminp(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E20AC00, rd, rn, rm, shape)

    def neon_cmtst(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E208C00, rd, rn, rm, shape)

    def neon_cmge(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E203C00, rd, rn, rm, shape)

    def neon_cmhi(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E203400, rd, rn, rm, shape)

    def neon_cmhs(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E203C00, rd, rn, rm, shape)

    def neon_cmgt0(self, rd, rn, shape="16b"):
        self._neon_two(0x4E208800, rd, rn, shape)

    def neon_cmge0(self, rd, rn, shape="16b"):
        self._neon_two(0x6E208800, rd, rn, shape)

    def neon_cmlt0(self, rd, rn, shape="16b"):
        self._neon_two(0x4E20A800, rd, rn, shape)

    def neon_cmle0(self, rd, rn, shape="16b"):
        self._neon_two(0x6E209800, rd, rn, shape)

    def neon_cmeq0(self, rd, rn, shape="16b"):
        self._neon_two(0x4E209800, rd, rn, shape)

    def neon_sshl(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E204400, rd, rn, rm, shape)

    def neon_ushl(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E204400, rd, rn, rm, shape)

    def neon_sabd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E207400, rd, rn, rm, shape)

    def neon_uabd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E207400, rd, rn, rm, shape)

    def neon_saba(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E207C00, rd, rn, rm, shape)

    def neon_uaba(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E207C00, rd, rn, rm, shape)

    def neon_shadd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E200400, rd, rn, rm, shape)

    def neon_uhadd(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E200400, rd, rn, rm, shape)

    def neon_shsub(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E202400, rd, rn, rm, shape)

    def neon_uhsub(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x6E202400, rd, rn, rm, shape)

    def neon_sqdmulh(self, rd, rn, rm, shape="8h"):
        self._neon_three(0x4E20B400, rd, rn, rm, shape)

    def neon_sqrdmulh(self, rd, rn, rm, shape="8h"):
        self._neon_three(0x6E20B400, rd, rn, rm, shape)

    def neon_bsl(self, rd, rn, rm):
        self.emit(0x6E601C00 | rm << 16 | rn << 5 | rd)

    def neon_bit(self, rd, rn, rm):
        self.emit(0x6EA01C00 | rm << 16 | rn << 5 | rd)

    def neon_bif(self, rd, rn, rm):
        self.emit(0x6EE01C00 | rm << 16 | rn << 5 | rd)

    # long / widening three-different: sshape is the source shape (8b/4h/2s)
    def _neon_long(self, base, rd, rn, rm, sshape, q=False):
        self.emit(base | (0x40000000 if q else 0) | NEON_SHAPE[sshape] << 22 | rm << 16 | rn << 5 | rd)

    def neon_smull(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E20C000, rd, rn, rm, sshape, q)

    def neon_umull(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E20C000, rd, rn, rm, sshape, q)

    def neon_smlal(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E208000, rd, rn, rm, sshape, q)

    def neon_umlal(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E208000, rd, rn, rm, sshape, q)

    def neon_smlsl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E20A000, rd, rn, rm, sshape, q)

    def neon_umlsl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E20A000, rd, rn, rm, sshape, q)

    def neon_sqdmlal(self, rd, rn, rm, sshape="4h", q=False):
        self._neon_long(0x0E209000, rd, rn, rm, sshape, q)

    def neon_sqdmlsl(self, rd, rn, rm, sshape="4h", q=False):
        self._neon_long(0x0E20B000, rd, rn, rm, sshape, q)

    def neon_sqdmull(self, rd, rn, rm, sshape="4h", q=False):
        self._neon_long(0x0E20D000, rd, rn, rm, sshape, q)

    def neon_saddl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E200000, rd, rn, rm, sshape, q)

    def neon_uaddl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E200000, rd, rn, rm, sshape, q)

    def neon_ssubl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E202000, rd, rn, rm, sshape, q)

    def neon_usubl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E202000, rd, rn, rm, sshape, q)

    def neon_saddw(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E201000, rd, rn, rm, sshape, q)

    def neon_uaddw(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E201000, rd, rn, rm, sshape, q)

    def neon_ssubw(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E203000, rd, rn, rm, sshape, q)

    def neon_usubw(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E203000, rd, rn, rm, sshape, q)

    def neon_sabdl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E207000, rd, rn, rm, sshape, q)

    def neon_uabdl(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E207000, rd, rn, rm, sshape, q)

    def neon_sabal(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x0E205000, rd, rn, rm, sshape, q)

    def neon_uabal(self, rd, rn, rm, sshape="8b", q=False):
        self._neon_long(0x2E205000, rd, rn, rm, sshape, q)

    # two-register misc
    def _neon_two(self, base, rd, rn, shape=None, q=True, size=None):
        shp = size if size is not None else NEON_SHAPE[shape]
        self.emit(base | (0x40000000 if q else 0) | shp << 22 | rn << 5 | rd)

    def neon_abs(self, rd, rn, shape="16b"):
        self._neon_two(0x4E20B800, rd, rn, shape)

    def neon_neg(self, rd, rn, shape="16b"):
        self._neon_two(0x6E20B800, rd, rn, shape)

    def neon_sqabs(self, rd, rn, shape="16b"):
        self._neon_two(0x4E207800, rd, rn, shape)

    def neon_sqneg(self, rd, rn, shape="16b"):
        self._neon_two(0x6E207800, rd, rn, shape)

    def neon_not(self, rd, rn):
        self._neon_two(0x6E205800, rd, rn, size=0)

    def neon_cnt(self, rd, rn):
        self._neon_two(0x4E205800, rd, rn, size=0)

    def neon_zip1(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E003800, rd, rn, rm, shape)

    def neon_zip2(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E007800, rd, rn, rm, shape)

    def neon_uzp1(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E001800, rd, rn, rm, shape)

    def neon_uzp2(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E005800, rd, rn, rm, shape)

    def neon_trn1(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E002800, rd, rn, rm, shape)

    def neon_trn2(self, rd, rn, rm, shape="16b"):
        self._neon_three(0x4E006800, rd, rn, rm, shape)

    def neon_rev64(self, rd, rn, shape="16b", q=True):
        self._neon_two(0x0E200800, rd, rn, shape, q)

    def neon_rev32(self, rd, rn, shape="16b", q=True):
        self._neon_two(0x2E200800, rd, rn, shape, q)

    def neon_rev16(self, rd, rn, shape="16b", q=True):
        self._neon_two(0x0E201800, rd, rn, shape, q)

    def neon_xtn(self, rd, rn, ssize, q=False):
        self.emit(0x0E212800 | (0x40000000 if q else 0) | ssize << 22 | rn << 5 | rd)

    def neon_sqxtn(self, rd, rn, ssize, q=False):
        self.emit(0x0E214800 | (0x40000000 if q else 0) | ssize << 22 | rn << 5 | rd)

    def neon_uqxtn(self, rd, rn, ssize, q=False):
        self.emit(0x2E214800 | (0x40000000 if q else 0) | ssize << 22 | rn << 5 | rd)

    def neon_sqxtun(self, rd, rn, ssize, q=False):
        self.emit(0x2E212800 | (0x40000000 if q else 0) | ssize << 22 | rn << 5 | rd)

    def neon_uaddlp(self, rd, rn, shape="16b"):
        self._neon_two(0x6E202800, rd, rn, shape)

    def neon_saddlp(self, rd, rn, shape="16b"):
        self._neon_two(0x4E202800, rd, rn, shape)

    def neon_fcvtn(self, rd, rn, dbl=False, q=False):
        self.emit((0x0E616800 if dbl else 0x0E216800) | (0x40000000 if q else 0) | rn << 5 | rd)

    def neon_fcvtl(self, rd, rn, dbl=False, q=False):
        self.emit((0x0E617800 if dbl else 0x0E217800) | (0x40000000 if q else 0) | rn << 5 | rd)

    # two-register conversions and rounding; dbl selects the 64-bit element form
    def _neon_fpconvert(self, base, rd, rn, dbl):
        self.emit(base | (0x400000 if dbl else 0) | rn << 5 | rd)

    def neon_scvtf(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E21D800, rd, rn, dbl)

    def neon_ucvtf(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6E21D800, rd, rn, dbl)

    def neon_fcvtzs(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA1B800, rd, rn, dbl)

    def neon_fcvtzu(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6EA1B800, rd, rn, dbl)

    def neon_fcvtns(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E21A800, rd, rn, dbl)

    def neon_fcvtps(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA1A800, rd, rn, dbl)

    def neon_fcvtms(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E21B800, rd, rn, dbl)

    def neon_fcvtas(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E21C800, rd, rn, dbl)

    def neon_frintn(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E218800, rd, rn, dbl)

    def neon_frintm(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4E219800, rd, rn, dbl)

    def neon_frintp(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA18800, rd, rn, dbl)

    def neon_frintz(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA19800, rd, rn, dbl)

    def neon_frintx(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6E219800, rd, rn, dbl)

    def neon_frinta(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6E218800, rd, rn, dbl)

    def neon_frinti(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6EA19800, rd, rn, dbl)

    def fabs_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA0F800, rd, rn, dbl)

    def fneg_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6EA0F800, rd, rn, dbl)

    def _fp_cmp_v(self, base, rd, rn, rm, dbl):
        self.emit(base | (0x400000 if dbl else 0) | rm << 16 | rn << 5 | rd)

    def fcmeq_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4E20E400, rd, rn, rm, dbl)

    def fcmgt_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x6EA0E400, rd, rn, rm, dbl)

    def fcmge_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x6E20E400, rd, rn, rm, dbl)

    def fcmgt0_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA0C800, rd, rn, dbl)

    def fcmge0_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6EA0C800, rd, rn, dbl)

    def fcmeq0_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA0D800, rd, rn, dbl)

    def fcmle0_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x6EA0D800, rd, rn, dbl)

    def fcmlt0_v(self, rd, rn, dbl=False):
        self._neon_fpconvert(0x4EA0E800, rd, rn, dbl)

    def fmin_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4EA0F400, rd, rn, rm, dbl)

    def fmax_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4E20F400, rd, rn, rm, dbl)

    def fminnm_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4EA0C400, rd, rn, rm, dbl)

    def fmaxnm_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4E20C400, rd, rn, rm, dbl)

    def fmla_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4E20CC00, rd, rn, rm, dbl)

    def fmls_v(self, rd, rn, rm, dbl=False):
        self._fp_cmp_v(0x4EA0CC00, rd, rn, rm, dbl)

    # across-lanes reductions
    def _neon_across(self, base, rd, rn, shape, q=True):
        self.emit(base | (0x40000000 if q else 0) | NEON_SHAPE[shape] << 22 | rn << 5 | rd)

    def neon_addv(self, rd, rn, shape="16b", q=True):
        self._neon_across(0x0E31B800, rd, rn, shape, q)

    def neon_saddlv(self, rd, rn, shape="16b"):
        self._neon_across(0x0E303800, rd, rn, shape)

    def neon_uaddlv(self, rd, rn, shape="16b"):
        self._neon_across(0x2E303800, rd, rn, shape)

    def neon_smaxv(self, rd, rn, shape="16b"):
        self._neon_across(0x0E30A800, rd, rn, shape)

    def neon_sminv(self, rd, rn, shape="16b"):
        self._neon_across(0x0E31A800, rd, rn, shape)

    def neon_umaxv(self, rd, rn, shape="16b"):
        self._neon_across(0x2E30A800, rd, rn, shape)

    def neon_uminv(self, rd, rn, shape="16b"):
        self._neon_across(0x2E31A800, rd, rn, shape)

    def neon_fmaxv(self, rd, rn):
        self.emit(0x6E30F800 | rn << 5 | rd)

    def neon_fminv(self, rd, rn):
        self.emit(0x6EB0F800 | rn << 5 | rd)

    # immediate shifts/narrowing/widening
    def neon_shrn(self, rd, rn, dshape, shift, q=False):
        bits = NEON_ESIZE[dshape]
        assert 1 <= shift <= bits
        self.emit(0x0F008400 | (0x40000000 if q else 0) | (2 * bits - shift) << 16 | rn << 5 | rd)

    def neon_sshll(self, rd, rn, dshape, shift=0, q=False, unsigned=False):
        bits = NEON_ESIZE[dshape] // 2
        assert 0 <= shift < bits
        self.emit(0x0F00A400 | (0x20000000 if unsigned else 0) | (0x40000000 if q else 0) |
                  (bits + shift) << 16 | rn << 5 | rd)

    # element/lane moves
    def _neon_imm5(self, size, lane):
        return (lane << ({1: 1, 2: 2, 4: 3, 8: 4}[size])) | size

    def neon_umov(self, rd, rn, size, lane, x=False):
        self.emit(0x0E003C00 | self._neon_imm5(size, lane) << 16 | (0x40000000 if x else 0) |
                  rn << 5 | rd)

    def neon_smov(self, rd, rn, size, lane, x=False):
        self.emit(0x0E002C00 | self._neon_imm5(size, lane) << 16 | (0x40000000 if x else 0) |
                  rn << 5 | rd)

    def neon_dup_gpr(self, rd, rn, size):
        self.emit(0x4E000C00 | size << 16 | rn << 5 | rd)

    def neon_dup_elem(self, rd, rn, size, lane):
        self.emit(0x4E000400 | self._neon_imm5(size, lane) << 16 | rn << 5 | rd)

    def neon_ins_gpr(self, rd, rn, size, lane):
        self.emit(0x4E001C00 | self._neon_imm5(size, lane) << 16 | rn << 5 | rd)

    def neon_movi_b(self, rd, imm8):
        imm8 &= 0xFF
        self.emit(0x4F00E400 | ((imm8 >> 5) & 7) << 16 | (imm8 & 0x1F) << 5 | rd)

    # scalar FP
    def fcmp_s(self, rn, rm, dbl=False):
        self.emit((0x1E602000 if dbl else 0x1E202000) | rm << 16 | rn << 5)

    def fcvt_s_d(self, rd, rn):
        self.emit(0x1E624000 | rn << 5 | rd)

    def fcvt_d_s(self, rd, rn):
        self.emit(0x1E22C000 | rn << 5 | rd)

    def scvtf_s_w(self, rd, rn):
        self.emit(0x1E220000 | rn << 5 | rd)

    def scvtf_s_x(self, rd, rn):
        self.emit(0x9E220000 | rn << 5 | rd)

    def scvtf_d_w(self, rd, rn):
        self.emit(0x1E620000 | rn << 5 | rd)

    def scvtf_d_x(self, rd, rn):
        self.emit(0x9E620000 | rn << 5 | rd)

    def fcvtzs_w_s(self, rd, rn):
        self.emit(0x1E380000 | rn << 5 | rd)

    def fcvtzs_x_s(self, rd, rn):
        self.emit(0x9E380000 | rn << 5 | rd)

    def fcvtzs_w_d(self, rd, rn):
        self.emit(0x1E780000 | rn << 5 | rd)

    def fcvtzs_x_d(self, rd, rn):
        self.emit(0x9E780000 | rn << 5 | rd)

    def fcvtns_w_s(self, rd, rn):
        self.emit(0x1E200000 | rn << 5 | rd)

    def fcvtns_x_s(self, rd, rn):
        self.emit(0x9E200000 | rn << 5 | rd)

    def fcvtns_w_d(self, rd, rn):
        self.emit(0x1E600000 | rn << 5 | rd)

    def fcvtns_x_d(self, rd, rn):
        self.emit(0x9E600000 | rn << 5 | rd)

    def _frint_s(self, base, rd, rn, dbl):
        self.emit(base | (0x400000 if dbl else 0) | rn << 5 | rd)

    def frintn_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E244000, rd, rn, dbl)

    def frintm_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E254000, rd, rn, dbl)

    def frintp_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E24C000, rd, rn, dbl)

    def frintz_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E25C000, rd, rn, dbl)

    def fabs_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E20C000, rd, rn, dbl)

    def fneg_s(self, rd, rn, dbl=False):
        self._frint_s(0x1E214000, rd, rn, dbl)

    def fmov_s(self, rd, rn):
        self.emit(0x1E204000 | rn << 5 | rd)


# ---------------------------------------------------------------------------
# guest->host register/flag contract
# ---------------------------------------------------------------------------

# guest reg -> host reg. Scratch: x0-x4, x16(ADDR_T), x17(GTMP), x30(LINK). x28=ctx. x18 free.
GMAP = {0: 19, 1: 20, 2: 21, 3: 22, 4: 23, 5: 24, 6: 25, 7: 26,
        8: 27, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15}
CTX_REG = 28
ADDR_T = 16
GTMP = 17
T0, T1, T2, T3 = 0, 1, 2, 3
LINK = 30

CTX_EFLAGS = 0x00
CTX_RES = 0x08
CTX_A = 0x10
CTX_B = 0x18

EF_CF, EF_PF, EF_AF, EF_ZF, EF_SF, EF_OF = 0x1, 0x4, 0x10, 0x40, 0x80, 0x800

# guest xmm0..xmm15 -> host v16..v31; v0/v1 are SIMD scratch for memory sources, shifts and
# shuffle indices. The integer runtime never touches vector registers.
XMM_BASE = 16
VTMP, VTMP2, VTMP3, VTMP4, VTMP5, VTMP6, VTMP7 = 0, 1, 2, 3, 4, 5, 6

# legacy SSE mnemonics handled by _emit_simd
SSE_PACKED = {}
for _stem, _method in (("padd", "neon_add"), ("psub", "neon_sub")):
    for _suf, _shape in (("b", "16b"), ("w", "8h"), ("d", "4s"), ("q", "2d")):
        SSE_PACKED[_stem + _suf] = (_method, _shape)
for _stem, _method in (("padds", "neon_sqadd"), ("paddus", "neon_uqadd"),
                       ("psubs", "neon_sqsub"), ("psubus", "neon_uqsub"),
                       ("pavg", "neon_urhadd")):
    for _suf, _shape in (("b", "16b"), ("w", "8h")):
        SSE_PACKED[_stem + _suf] = (_method, _shape)
for _stem, _method in (("pcmpeq", "neon_cmeq"), ("pcmpgt", "neon_cmgt")):
    for _suf, _shape in (("b", "16b"), ("w", "8h"), ("d", "4s")):
        SSE_PACKED[_stem + _suf] = (_method, _shape)
SSE_PACKED.update({
    "pminub": ("neon_umin", "16b"), "pmaxub": ("neon_umax", "16b"),
    "pminsw": ("neon_smin", "8h"), "pmaxsw": ("neon_smax", "8h"),
})
SSE_SHIFT_INFO = {
    "psrlw": ("ushr", "8h"), "psraw": ("sshr", "8h"), "psllw": ("shl", "8h"),
    "psrld": ("ushr", "4s"), "psrad": ("sshr", "4s"), "pslld": ("shl", "4s"),
    "psrlq": ("ushr", "2d"), "psllq": ("shl", "2d"),
}
SSE_LOGIC = {
    "andps": "and", "andpd": "and", "pand": "and",
    "andnps": "andn", "andnpd": "andn", "pandn": "andn",
    "orps": "or", "orpd": "or", "por": "or",
    "xorps": "xor", "xorpd": "xor", "pxor": "xor",
}
SSE_FP_STEMS = {"add", "sub", "mul", "div", "sqrt"}
SSE_PACKED.update({
    "pmullw": ("neon_mul", "8h"), "pmulld": ("neon_mul", "4s"),
    "pcmpeqq": ("neon_cmeq", "2d"), "pcmpgtq": ("neon_cmgt", "2d"),
    "pminsb": ("neon_smin", "16b"), "pmaxsb": ("neon_smax", "16b"),
    "pminsd": ("neon_smin", "4s"), "pmaxsd": ("neon_smax", "4s"),
    "pminuw": ("neon_umin", "8h"), "pmaxuw": ("neon_umax", "8h"),
    "pminud": ("neon_umin", "4s"), "pmaxud": ("neon_umax", "4s"),
    "pabsb": ("neon_abs", "16b"), "pabsw": ("neon_abs", "8h"), "pabsd": ("neon_abs", "4s"),
})
# x86 unpack/pack forms map onto NEON zip/unpack and narrowing steps.
SSE_UNPACK = {
    "punpcklbw": ("neon_zip1", "16b"), "punpckhbw": ("neon_zip2", "16b"),
    "punpcklwd": ("neon_zip1", "8h"), "punpckhwd": ("neon_zip2", "8h"),
    "punpckldq": ("neon_zip1", "4s"), "punpckhdq": ("neon_zip2", "4s"),
    "punpcklqdq": ("neon_zip1", "2d"), "punpckhqdq": ("neon_zip2", "2d"),
    "unpcklps": ("neon_zip1", "4s"), "unpckhps": ("neon_zip2", "4s"),
    "unpcklpd": ("neon_zip1", "2d"), "unpckhpd": ("neon_zip2", "2d"),
}


class UnhandledInsn(Exception):
    def __init__(self, ins, why):
        super().__init__(f"{ins.mnem} at {ins.addr:#x}: {why}")
        self.why = why


class FunctionTranslator:
    """Translate decoded Insn objects of one function to arm64 via self.asm.

    `ns` prefixes the function-local "S*" labels so several translators can be
    merged into one Asm image without collisions ("G*" labels are guest VAs and
    already unique; "X*" exit stubs dedupe by VA)."""

    def __init__(self, insns, ns=""):
        self.insns = [i for i in insns if not i.unknown and not i.error]
        self.by_addr = {i.addr: i for i in self.insns}
        self.asm = Asm()
        self.stats = {"insns": 0, "unhandled": []}
        self._lbl_ctr = 0
        self.ns = ns
        self.exit_stubs = {}   # guest_va -> label
        self._collect_leaders()
        self._flag_analysis()

    # -- CFG + flag liveness -------------------------------------------------
    def _collect_leaders(self):
        self.leaders = {self.insns[0].addr}
        for i, ins in enumerate(self.insns):
            if ins.kind in ("branch", "call") and ins.ops and ins.ops[0][0] == "a":
                t = ins.ops[0][1]
                if t in self.by_addr:
                    self.leaders.add(t)
            if ins.kind in ("branch", "ret", "call", "trap") and i + 1 < len(self.insns):
                self.leaders.add(self.insns[i + 1].addr)
        self.blocks = []
        cur = []
        for ins in self.insns:
            if ins.addr in self.leaders and cur:
                self.blocks.append(cur)
                cur = []
            cur.append(ins)
        if cur:
            self.blocks.append(cur)

    def _flag_analysis(self):
        """Per-block flag liveness; produces:
          needed[addr]    - flags a writer must produce (consumed downstream before rewrite)
          mat             - writer addrs that must store the canonical ctx flag word
          arm_path[addr]  - consumer addr -> producer Insn for the arm-NZCV path, else None
        """
        idx = self.by_addr
        succ = {}
        for bi, b in enumerate(self.blocks):
            last = b[-1]
            s = []
            fall = self.blocks[bi + 1][0].addr if bi + 1 < len(self.blocks) else None
            if last.kind == "branch":
                if last.cc != "al" and fall:
                    s.append(fall)
                if last.ops and last.ops[0][0] == "a" and last.ops[0][1] in idx:
                    s.append(last.ops[0][1])
            elif last.kind == "call":
                if fall:
                    s.append(fall)
                if last.ops and last.ops[0][0] == "a" and last.ops[0][1] in idx:
                    s.append(last.ops[0][1])
            elif last.kind in ("ret", "trap"):
                pass
            elif fall:
                s.append(fall)
            succ[b[0].addr] = s

        live_in = {b[0].addr: set() for b in self.blocks}
        live_out = {b[0].addr: set() for b in self.blocks}
        for _ in range(64):
            changed = False
            for b in reversed(self.blocks):
                key = b[0].addr
                out = set()
                for s in succ[key]:
                    out |= live_in[s]
                live = set(out)
                for ins in reversed(b):
                    if not _is_var_shift(ins):
                        live -= set(ins.flags_w)
                    live |= set(ins.flags_r)
                if out != live_out[key]:
                    live_out[key] = out
                    changed = True
                if live != live_in[key]:
                    live_in[key] = live
                    changed = True
            if not changed:
                break
        self.live_in = live_in

        self.needed = {}
        for b in self.blocks:
            live = set(live_out[b[0].addr])
            for ins in reversed(b):
                self.needed[ins.addr] = set(live) & set(ins.flags_w)
                if not _is_var_shift(ins):
                    live -= set(ins.flags_w)
                live |= set(ins.flags_r)

        # materialize: writer whose written flags are live at block end stores the ctx word
        self.mat = set()
        for b in self.blocks:
            pending = set(live_out[b[0].addr])
            if not pending:
                continue
            for ins in reversed(b):
                hit = pending & set(ins.flags_w)
                if hit:
                    self.mat.add(ins.addr)
                    if not _is_var_shift(ins):
                        pending -= hit   # var shift keeps flags alive on count 0
                if not pending:
                    break

        # per-consumer producer: the arm-NZCV path is allowed only when the last
        # instruction that touched NZCV is a clean flag producer that is the single
        # nearest writer of every flag the consumer reads. NZCV clobberers are
        # barriers; anything else must come from ctx, so each writer is materialized
        # (with a write mask, so partial writers keep the other flags).
        self.arm_path = {}
        for b in self.blocks:
            writers = []
            last_arm = None
            last_ok = False
            var_since = []
            for ins in b:
                if ins.flags_r:
                    need = set(ins.flags_r)
                    nearest = {}
                    for w in reversed(writers):
                        for f in need - set(nearest):
                            if f in w.flags_w:
                                nearest[f] = w
                    prods = set(nearest.values())
                    ok = (last_arm is not None and last_ok and prods == {last_arm}
                          and set(nearest) == need
                          and need <= set(FLAG_WRITERS.get(last_arm.mnem, "")))
                    if ok:
                        self.arm_path[ins.addr] = last_arm
                    else:
                        self.arm_path[ins.addr] = None
                        for w in prods:
                            self.mat.add(w.addr)
                        for v in var_since:
                            if need & set(v.flags_w):
                                self.mat.add(v.addr)
                clob = _nzcv_clobber(ins)
                if _is_var_shift(ins):
                    # count in CL may be zero, so this never defines the arm flags path
                    last_arm = ins
                    last_ok = False
                    var_since.append(ins)
                elif ins.flags_w or clob:
                    last_arm = ins
                    last_ok = (not clob) and ins.mnem in FLAG_WRITERS
                    if ins.flags_w:
                        writers.append(ins)

    # -- emit helpers ----------------------------------------------------------
    def _lbl(self, guest_addr):
        return f"G{guest_addr:x}"

    def _target_lbl(self, guest_addr):
        if guest_addr in self.by_addr:
            return self._lbl(guest_addr)
        if guest_addr not in self.exit_stubs:
            self._lbl_ctr += 1
            self.exit_stubs[guest_addr] = f"X{guest_addr:x}"
        return self.exit_stubs[guest_addr]

    def _skip_lbl(self):
        self._lbl_ctr += 1
        return f"{self.ns}S{self._lbl_ctr}"

    def _op_size(self, op):
        return op[1]["size"] if op[0] == "m" else op[2]

    def _load(self, ins, op, dst, as_size=None):
        a = self.asm
        size = as_size or self._op_size(op)
        if op[0] == "r":
            _, reg, osz = op[0], op[1], op[2]
            hi8 = len(op) > 3 and op[3]
            g = GMAP[reg]
            if osz == 8 and as_size in (None, 8):
                if g != dst:
                    a.mov(dst, g)
            elif osz == 4:
                a.mov(dst, g, sf=0)
            elif osz == 2:
                a.uxth(dst, g)
            elif osz == 1:
                if hi8:
                    a.ubfx(dst, g, 8, 8, sf=0)
                else:
                    a.uxtb(dst, g)
            else:
                a.mov(dst, g, sf=0)
        elif op[0] == "i":
            mask = (1 << (size * 8)) - 1 if size < 8 else 0xFFFFFFFFFFFFFFFF
            a.li(dst, op[1] & mask)
        elif op[0] == "m":
            self._mem_addr(op[1], ADDR_T)
            a.ldr(dst, ADDR_T, 0, size=size)
        elif op[0] == "a":
            a.li(dst, op[1])
        else:
            raise UnhandledInsn(ins, f"load {op}")

    def _store(self, ins, op, src):
        a = self.asm
        if op[0] == "r":
            _, reg, osz = op[0], op[1], op[2]
            hi8 = len(op) > 3 and op[3]
            g = GMAP[reg]
            if osz == 8:
                if g != src:
                    a.mov(g, src)
            elif osz == 4:
                a.mov(g, src, sf=0)
            elif osz == 2:
                a.bfi(g, src, 0, 16)
            else:
                a.bfi(g, src, 8, 8) if hi8 else a.bfi(g, src, 0, 8)
        elif op[0] == "m":
            self._mem_addr(op[1], ADDR_T)
            a.str(src, ADDR_T, 0, size=self._op_size(op))
        else:
            raise UnhandledInsn(ins, f"store {op}")

    def _mem_addr(self, m, rd, sf=1):
        """Effective address of m into rd (32-bit arithmetic when sf=0, as a 32-bit
        LEA needs). sf=0 is only used with a destination register rd; memory accesses
        keep sf=1. GTMP stages large displacements so rd may alias a base/index reg."""
        a = self.asm
        disp = m["disp"]
        if m["rip"] or m.get("moffs") or (m["base"] is None and m["index"] is None):
            a.li(rd, (m["abs"] if m["abs"] is not None else disp) & 0xFFFFFFFFFFFFFFFF)
            if sf == 0:
                a.mov(rd, rd, sf=0)
            return
        base, idx = m["base"], m["index"]
        if idx is None:
            gb = GMAP[base]
            if disp == 0:
                if gb != rd:
                    a.mov(rd, gb, sf)
                elif sf == 0:
                    a.mov(rd, rd, sf=0)
            elif -4096 < disp < 4096:
                (a.add if disp > 0 else a.sub)(rd, gb, abs(disp), sf)
            else:
                a.li(GTMP, disp)
                a.add_r(rd, gb, GTMP, sf)
            return
        if base is not None:
            a.add_r(rd, GMAP[base], GMAP[idx], sf=sf, shift=0, imm6=m["scale"])
            if disp:
                if -4096 < disp < 4096:
                    (a.add if disp > 0 else a.sub)(rd, rd, abs(disp), sf)
                else:
                    a.li(GTMP, disp)
                    a.add_r(rd, rd, GTMP, sf)
        else:
            a.lsl(rd, GMAP[idx], m["scale"], sf)
            if disp:
                if -4096 < disp < 4096:
                    (a.add if disp > 0 else a.sub)(rd, rd, abs(disp), sf)
                else:
                    a.li(GTMP, disp)
                    a.add_r(rd, rd, GTMP, sf)

    def _stash_res(self, ins, res_reg):
        # ctx.res feeds PF (parity of the low byte) and AF. Only producers that
        # actually write P or A may update it; otherwise a partial writer such as
        # rol/ror would corrupt the PF of the previous result.
        fw = FLAG_WRITERS.get(ins.mnem, "")
        if "P" not in fw and "A" not in fw:
            return
        need = self.needed.get(ins.addr, set())
        if "P" in need or "A" in need or ins.addr in self.mat:
            self.asm.stur(res_reg, CTX_REG, CTX_RES, size=8)

    def _mkflags(self, kind, mask=_EF_ALL):
        a = self.asm
        a.movz(T0, kind, 0, sf=0)
        a.li(T1, mask)
        a.bl("rt_mkflags")

    def _producer_kind(self, prod):
        """rt_mkflags kind for a lone arm producer, or None if it already stored ctx."""
        if prod.mnem in ("sahf", "popf", "popcnt"):
            return None
        if prod.mnem in SUB_KIND and prod.mnem not in ("inc", "dec"):
            return 1
        if prod.mnem in LOGIC_KIND:
            return 2
        return 0

    # -- condition emission ----------------------------------------------------
    # arm cond encodings for a cc given the producer mnemonic. Values:
    #   "eq"..  single arm cond, "al" always, None = never taken,
    #   ("or",c1,c2) taken when either holds, ("and",c1,c2) taken when both hold.
    def _arm_cond(self, cc, mnem):
        if mnem in LOGIC_KIND:
            # C=V=0: o/b never taken, no/ae always; l<->mi, ge<->pl (V=0), be<->Z, a<->!Z
            return {"o": None, "no": "al", "b": None, "ae": "al", "e": "eq", "ne": "ne",
                    "be": "eq", "a": "ne", "s": "mi", "ns": "pl",
                    "p": "ctx", "np": "ctx",
                    "l": "mi", "ge": "pl", "le": ("or", "mi", "eq"), "g": ("and", "pl", "ne")}[cc]
        sub = mnem in SUB_KIND
        return {"o": "vs", "no": "vc", "b": "cc" if sub else "cs",
                "ae": "cs" if sub else "cc", "e": "eq", "ne": "ne",
                "be": "ls" if sub else ("or", "cs", "eq"),
                "a": "hi" if sub else ("and", "cc", "ne"),
                "s": "mi", "ns": "pl", "p": "ctx", "np": "ctx",
                "l": "lt", "ge": "ge", "le": "le", "g": "gt"}[cc]

    def _cond_branch(self, cond, lbl):
        """Emit a branch to lbl for a _arm_cond result; returns False when it can never be taken."""
        a = self.asm
        if cond == "al":
            a.b(lbl)
        elif cond is None:
            pass
            return False
        elif cond == "ctx":
            raise UnhandledInsn(None, "cond ctx")  # type: ignore
        elif isinstance(cond, tuple):
            if cond[0] == "or":
                a.bcond(cond[1], lbl)
                a.bcond(cond[2], lbl)
            else:
                skip = self._skip_lbl()
                a.bcond(INV[cond[1]], skip)
                a.bcond(cond[2], lbl)
                a.label(skip)
        else:
            a.bcond(cond, lbl)
        return True

    def _emit_jcc(self, ins):
        a = self.asm
        lbl = self._target_lbl(ins.ops[0][1])
        if ins.cc in ("p", "np"):
            self._parity_jcc(ins, lbl)
            return
        if self._producer_ok(ins):
            self._cond_branch(self._arm_cond(ins.cc, self.arm_path[ins.addr].mnem), lbl)
            return
        self._ctx_jcc(ins.cc, lbl)

    def _parity_jcc(self, ins, lbl):
        # parity is read from ctx.res; branch without touching NZCV (tst would clobber
        # the arm flag chain of later instructions)
        a = self.asm
        a.ldur(T0, CTX_REG, CTX_RES, size=8)
        a.eor_shift(T0, T0, T0, 1, 4, sf=0)
        a.eor_shift(T0, T0, T0, 1, 2, sf=0)
        a.eor_shift(T0, T0, T0, 1, 1, sf=0)
        a.and_i(T0, T0, 1, sf=0)
        if ins.cc == "p":
            a.cbz(T0, lbl, sf=0)
        else:
            a.cbnz(T0, lbl, sf=0)

    def _ctx_jcc(self, cc, lbl):
        a = self.asm
        a.ldr(T0, CTX_REG, CTX_EFLAGS, size=4)
        self._ctx_jcc_reg(cc, T0, lbl)

    def _ctx_jcc_reg(self, cc, w, lbl):
        # Test bits with AND + CBZ/CBNZ, never with TST/SUBS: a ctx-path condition
        # must not clobber arm NZCV, which still carries the current flag chain.
        a = self.asm
        simple = {"e": (EF_ZF, True), "ne": (EF_ZF, False), "b": (EF_CF, True),
                  "ae": (EF_CF, False), "s": (EF_SF, True), "ns": (EF_SF, False),
                  "o": (EF_OF, True), "no": (EF_OF, False),
                  "p": (EF_PF, True), "np": (EF_PF, False)}
        if cc in simple:
            mask, nz = simple[cc]
            a.and_i(w, w, mask, sf=0)
            (a.cbnz if nz else a.cbz)(w, lbl, sf=0)
            return
        if cc == "be":                      # CF=1 or ZF=1
            a.tbnz(w, 0, lbl)
            a.tbnz(w, 6, lbl)
            return
        if cc == "a":                       # CF=0 and ZF=0
            skip = self._skip_lbl()
            a.tbnz(w, 0, skip)
            a.tbz(w, 6, lbl)
            a.label(skip)
            return
        if cc in ("l", "ge", "le", "g"):
            a.eor_shift(T1, w, w, 1, 4, sf=0)  # T1 bit7 = SF ^ OF
            if cc == "l":
                a.tbnz(T1, 7, lbl)
            elif cc == "ge":
                a.tbz(T1, 7, lbl)
            elif cc == "le":
                a.tbnz(T1, 7, lbl)
                a.tbnz(w, 6, lbl)
            else:
                skip = self._skip_lbl()
                a.tbnz(T1, 7, skip)
                a.tbz(w, 6, lbl)
                a.label(skip)
            return
        raise UnhandledInsn(None, f"ctx cc {cc}")  # type: ignore

    # -- integer ops -------------------------------------------------------------
    def _emit_alu(self, ins):
        m = ins.mnem
        if m in ("cmp", "test"):
            self._emit_cmp(ins)
            return
        if m in ("inc", "dec"):
            self._emit_incdec(ins)
            return
        if m in ("adc", "sbb"):
            self._emit_adcsbb(ins)
            return
        if m in ("neg", "not"):
            self._emit_negnot(ins)
            return
        if m in ("clc", "stc", "cmc"):
            self._emit_flagctl(ins)
            return
        if m in ("sahf", "lahf"):
            a = self.asm
            if m == "sahf":
                # NZCV from ah: N=ah7, Z=ah6, C=ah0 (x86 polarity); V left as-is.
                # eflags word: replace SZ_A_P_C bits (mask 0xD5) from ah.
                a.ubfx(T0, GMAP[0], 8, 8)
                a.mrs_nzcv(GTMP)
                a.and_i(GTMP, GTMP, 0x1FFFFFFF)      # keep V, clear N Z C
                a.ubfx(T1, T0, 7, 1)
                a.bfi(GTMP, T1, 31, 1)
                a.ubfx(T1, T0, 6, 1)
                a.bfi(GTMP, T1, 30, 1)
                a.bfi(GTMP, T0, 29, 1)               # ah0 -> C
                a.msr_nzcv(GTMP)
                # low byte := (ah & 0xD5) | 0x02 (bits 1/3/5 fixed, like hardware)
                a.movz(T2, 2, 0, sf=0)
                a.ubfx(T1, T0, 0, 1, sf=0)
                a.orr_r(T2, T2, T1, sf=0)          # CF + bit 1
                a.ubfx(T1, T0, 2, 1, sf=0)
                a.bfi(T2, T1, 2, 1)                # PF
                a.ubfx(T1, T0, 4, 1, sf=0)
                a.bfi(T2, T1, 4, 1)                # AF
                a.ubfx(T1, T0, 6, 2, sf=0)         # ZF, SF
                a.lsl(T1, T1, 6)
                a.orr_r(T2, T2, T1, sf=0)
                a.ldr(T1, CTX_REG, CTX_EFLAGS, size=4)
                a.bfi(T1, T2, 0, 8)
                a.str(T1, CTX_REG, CTX_EFLAGS, size=4)
                a.ubfx(T1, T0, 2, 1)               # PF = ah bit 2
                a.eor_i(T1, T1, 1, sf=0)           # odd-parity marker for ctx.res readers
                a.stur(T1, CTX_REG, CTX_RES, size=8)
            else:
                prod = self.arm_path.get(ins.addr)
                kind = self._producer_kind(prod) if prod is not None else None
                if kind is not None:
                    self._mkflags(kind)
                # AH := (EFLAGS & 0xD5) | 0x02; bits 1/3/5 are fixed
                a.ldr(T0, CTX_REG, CTX_EFLAGS, size=4)
                a.movz(T2, 2, 0, sf=0)
                a.ubfx(T1, T0, 0, 1, sf=0)
                a.orr_r(T2, T2, T1, sf=0)          # CF + bit 1
                a.ubfx(T1, T0, 2, 1, sf=0)
                a.bfi(T2, T1, 2, 1)                # PF
                a.ubfx(T1, T0, 4, 1, sf=0)
                a.bfi(T2, T1, 4, 1)                # AF
                a.ubfx(T1, T0, 6, 2, sf=0)         # ZF, SF
                a.lsl(T1, T1, 6)
                a.orr_r(T2, T2, T1, sf=0)
                a.bfi(GMAP[0], T2, 8, 8)
            return
        a = self.asm
        if m not in ("add", "sub", "and", "or", "xor"):
            raise UnhandledInsn(ins, m)
        dst, src = ins.ops
        sz = self._op_size(dst)
        need = self.needed.get(ins.addr, set())
        flaggy = bool(need) or ins.addr in self.mat
        sf = 1 if sz == 8 else 0
        dreg = dst[0] == "r" and not (len(dst) > 3 and dst[3])
        # register-direct fast path for 32/64-bit ops: one or two arm instructions
        # instead of load-source, load-destination, op, store-result. Covers flagless
        # and flag-writing forms (the arm op sets NZCV itself; logical flag ops clear
        # C/V on arm, and the immediate forms with the result in a register need a
        # separate TST to set NZCV).
        if dreg and sz >= 4:
            gd = GMAP[dst[1]]
            src_reg = src[0] == "r" and src[2] == sz
            src_mem = src[0] == "m" and self._op_size(src) == sz
            imm_ok = False
            uval = sv = 0
            if src[0] == "i":
                bits = sz * 8
                uval = src[1] & ((1 << bits) - 1)
                sv = uval - (1 << bits) if uval >> (bits - 1) else uval
                if m in ("add", "sub"):
                    imm_ok = -4095 <= sv <= 4095
                elif -4095 <= sv <= 4095:
                    imm_ok = sv == -1 or _bitmask_imm(uval, bits) is not None
            if src_reg or src_mem or imm_ok:
                if src_mem:
                    self._load(ins, src, T1)     # address + load, then same as a register source
                gs = T1 if src_mem else (GMAP[src[1]] if src_reg else None)
                if "A" in need:                 # original operands for AF reconstruction
                    a.stur(gd, CTX_REG, CTX_A, size=8)
                    if src_reg or src_mem:
                        a.stur(gs, CTX_REG, CTX_B, size=8)
                    else:
                        a.li(T1, uval)
                        a.stur(T1, CTX_REG, CTX_B, size=8)
                if m == "add":
                    if src_reg or src_mem:
                        (a.adds_r if flaggy else a.add_r)(gd, gd, gs, sf)
                    else:
                        (a.adds if flaggy else a.add)(gd, gd, sv, sf)
                elif m == "sub":
                    if src_reg or src_mem:
                        (a.subs_r if flaggy else a.sub_r)(gd, gd, gs, sf)
                    else:
                        (a.subs if flaggy else a.sub)(gd, gd, sv, sf)
                elif m == "and":
                    if src_reg or src_mem:
                        (a.ands_r if flaggy else a.and_r)(gd, gd, gs, sf)
                    elif sv == -1:
                        if sf == 0:
                            a.mov(gd, gd, sf=0)         # 32-bit result zero-extends
                        if flaggy:
                            a.tst_r(gd, gd, sf)
                    else:
                        a.and_i(gd, gd, uval, sf)
                        if flaggy:
                            a.tst_r(gd, gd, sf)
                else:                            # or / xor
                    if src_reg or src_mem:
                        (a.orr_r if m == "or" else a.eor_r)(gd, gd, gs, sf)
                    elif m == "or":
                        if sv == -1:
                            a.mvn(gd, 31, sf)           # OR with -1 gives all ones
                        else:
                            a.orr_i(gd, gd, uval, sf)
                    else:
                        if sv == -1:
                            a.mvn(gd, gd, sf)
                        else:
                            a.eor_i(gd, gd, uval, sf)
                    if flaggy:
                        a.tst_r(gd, gd, sf)
                self._stash_res(ins, gd)
                self._maybe_mkflags(ins)
                return
        self._load(ins, src, T1, as_size=sz)
        self._load(ins, dst, T0, as_size=sz)
        # partial-width ops compute in a widened temp to get correct N/Z at sz;
        # stash unshifted operands first for lazy AF
        if "A" in need:
            a.stur(T0, CTX_REG, CTX_A, size=8)
            a.stur(T1, CTX_REG, CTX_B, size=8)
        sh = (32 - sz * 8) if sz < 4 else 0
        if sh:
            a.lsl(T0, T0, sh, sf=0)
            a.lsl(T1, T1, sh, sf=0)
        self._alu_emit(ins, m, T0, T1, sf, flaggy)
        if sh:
            a.lsr(T0, T0, sh, sf=0)
        self._store(ins, dst, T0)
        self._stash_res(ins, T0)
        self._maybe_mkflags(ins)

    def _alu_emit(self, ins, m, rd, rm, sf, flaggy):
        a = self.asm
        if m == "add":
            (a.adds_r if flaggy else a.add_r)(rd, rd, rm, sf)
        elif m == "sub":
            (a.subs_r if flaggy else a.sub_r)(rd, rd, rm, sf)
        elif m == "and":
            # ANDS (and TST) already clear C and V on arm; no extra work needed
            (a.ands_r if flaggy else a.and_r)(rd, rd, rm, sf)
        elif m in ("or", "xor"):
            (a.orr_r if m == "or" else a.eor_r)(rd, rd, rm, sf)
            if flaggy:
                a.tst_r(rd, rd, sf)
        else:
            raise UnhandledInsn(ins, m)

    def _maybe_mkflags(self, ins):
        if ins.addr in self.mat:
            # rt_mkflags normalizes C polarity itself (kind 1 = subtract kind) and
            # preserves NZCV, so arm-path consumers are not affected. The mask keeps
            # flags this producer does not write (C for inc/dec, V for shifts, ...).
            if ins.mnem in SUB_KIND and ins.mnem not in ("inc", "dec"):
                kind = 1
            elif ins.mnem in LOGIC_KIND:
                kind = 2
            else:
                kind = 0
            self._mkflags(kind, _flag_mask(FLAG_WRITERS.get(ins.mnem, "NZCVPA")))

    def _emit_cmp(self, ins):
        a = self.asm
        m = ins.mnem
        dst, src = ins.ops
        sz = self._op_size(dst)
        need = self.needed.get(ins.addr, set())
        stash = "P" in need or "A" in need or ins.addr in self.mat
        sf = 1 if sz == 8 else 0
        dreg = dst[0] == "r" and not (len(dst) > 3 and dst[3])
        # register-direct compare/test: the destination stays in its guest register and
        # the immediate is sign-extended to the operand size like x86 does.
        if not stash and sz >= 4 and dst[0] == "m" and src[0] == "r" and src[2] == sz:
            # compare memory with a register: load the memory operand once
            self._load(ins, dst, T0)
            (a.cmp_r if m == "cmp" else a.tst_r)(T0, GMAP[src[1]], sf)
            return
        if not stash and dreg and sz >= 4:
            gd = GMAP[dst[1]]
            if src[0] == "r" and src[2] == sz:
                gs = GMAP[src[1]]
                (a.cmp_r if m == "cmp" else a.tst_r)(gd, gs, sf)
                return
            if src[0] == "i":
                bits = sz * 8
                uval = src[1] & ((1 << bits) - 1)
                sv = uval - (1 << bits) if uval >> (bits - 1) else uval
                if m == "cmp":
                    if -4095 <= sv <= 4095:
                        a.cmp(gd, sv, sf)
                        return
                elif sv == -1:
                    a.tst_r(gd, gd, sf)
                    return
                elif _bitmask_imm(uval, bits) is not None:
                    a.tst_i(gd, uval, sf)
                    return
            self._load(ins, src, T1, as_size=sz)
            (a.cmp_r if m == "cmp" else a.tst_r)(gd, T1, sf)
            return
        self._load(ins, src, T1, as_size=sz)
        self._load(ins, dst, T0, as_size=sz)
        # stash unshifted result/operands before widening for flag semantics
        if stash:
            if m == "cmp":
                a.sub_r(T2, T0, T1, 1)
            else:
                a.and_r(T2, T0, T1, 1)
            a.stur(T2, CTX_REG, CTX_RES, size=8)
            if "A" in need:
                a.stur(T0, CTX_REG, CTX_A, size=8)
                a.stur(T1, CTX_REG, CTX_B, size=8)
        sh = (32 - sz * 8) if sz < 4 else 0
        if sh:
            a.lsl(T0, T0, sh, sf=0)
            a.lsl(T1, T1, sh, sf=0)
        if m == "cmp":
            a.subs_r(31, T0, T1, sf)
        else:
            a.tst_r(T0, T1, sf)
        self._maybe_mkflags(ins)

    def _emit_incdec(self, ins):
        a = self.asm
        op = ins.ops[0]
        sz = self._op_size(op)
        need = self.needed.get(ins.addr, set())
        flaggy = bool(need) or ins.addr in self.mat
        stash_ab = "A" in need or ins.addr in self.mat
        sf = 1 if sz == 8 else 0
        st = a.adds if ins.mnem == "inc" else a.subs
        st_r = a.add if ins.mnem == "inc" else a.sub
        if op[0] == "r" and not (len(op) > 3 and op[3]) and sz >= 4:
            gd = GMAP[op[1]]
            if stash_ab:
                a.stur(gd, CTX_REG, CTX_A, size=8)    # original operand for AF
                a.movz(T1, 1, 0)
                a.stur(T1, CTX_REG, CTX_B, size=8)
            (st if flaggy else st_r)(gd, gd, 1, sf)
            self._stash_res(ins, gd)
            self._maybe_mkflags(ins)
            return
        self._load(ins, op, T0)
        if stash_ab:
            a.stur(T0, CTX_REG, CTX_A, size=8)
            a.movz(T1, 1, 0)
            a.stur(T1, CTX_REG, CTX_B, size=8)
        sh = (32 - sz * 8) if sz < 4 else 0
        if sh:
            # widen first, so add (1 << sh) in the top bits of the 32-bit lane
            a.lsl(T0, T0, sh, sf=0)
            a.movz(T2, 1, 0, sf=0)
            a.lsl(T2, T2, sh, sf=0)
            if flaggy:
                (a.adds_r if ins.mnem == "inc" else a.subs_r)(T0, T0, T2, sf)
            else:
                (a.add_r if ins.mnem == "inc" else a.sub_r)(T0, T0, T2, sf)
            a.lsr(T0, T0, sh, sf=0)
        else:
            (st if flaggy else st_r)(T0, T0, 1, sf)
        self._store(ins, op, T0)
        self._stash_res(ins, T0)
        self._maybe_mkflags(ins)

    def _emit_negnot(self, ins):
        a = self.asm
        op = ins.ops[0]
        sz = self._op_size(op)
        need = self.needed.get(ins.addr, set())
        flaggy = bool(need) or ins.addr in self.mat
        sf = 1 if sz == 8 else 0
        if op[0] == "r" and not (len(op) > 3 and op[3]) and sz >= 4:
            gd = GMAP[op[1]]
            if ins.mnem == "neg":
                if "A" in need:                # NEG is 0 - dst: operands 0 (A) and dst (B)
                    a.movz(T0, 0, 0, sf=0)
                    a.stur(T0, CTX_REG, CTX_A, size=8)
                    a.stur(gd, CTX_REG, CTX_B, size=8)
                (a.subs_r if flaggy else a.sub_r)(gd, 31, gd, sf)
                self._stash_res(ins, gd)
                self._maybe_mkflags(ins)
            else:
                a.mvn(gd, gd, sf)              # 32-bit MVN zero-extends the result
            return
        self._load(ins, op, T0)
        sh = (32 - sz * 8) if sz < 4 else 0
        if ins.mnem == "neg":
            if "A" in need:
                a.stur(T0, CTX_REG, CTX_A, size=8)
                a.movz(T1, 0, 0, sf=0)
                a.stur(T1, CTX_REG, CTX_B, size=8)
            if sh:
                a.lsl(T0, T0, sh, sf=0)
            a.subs_r(T0, 31, T0, sf)
            if sh:
                a.lsr(T0, T0, sh, sf=0)
        else:
            a.mvn(T0, T0, sf)
            if sz == 1:
                a.uxtb(T0, T0)
            elif sz == 2:
                a.uxth(T0, T0)
        self._store(ins, op, T0)
        self._stash_res(ins, T0)
        self._maybe_mkflags(ins)

    def _emit_flagctl(self, ins):
        a = self.asm
        m = ins.mnem
        if m == "clc" or m == "stc":
            a.mrs_nzcv(T0)
            if m == "clc":
                a.and_i(T0, T0, 0xDFFFFFFF, sf=0)
            else:
                a.orr_i(T0, T0, 0x20000000)
            a.msr_nzcv(T0)
        else:
            # cmc: new x86 CF = !old. arm C holds x86 C for add-kind producers and
            # !x86 C for sub-kind, so the toggle is a no-op exactly for sub-kind.
            prod = self.arm_path.get(ins.addr)
            if prod is not None and "C" in FLAG_WRITERS.get(prod.mnem, ""):
                if prod.mnem not in SUB_KIND:
                    a.mrs_nzcv(T0)
                    a.eor_i(T0, T0, 0x20000000)
                    a.msr_nzcv(T0)
            else:
                a.ldur(T0, CTX_REG, CTX_EFLAGS, size=8)
                a.eor_i(T0, T0, EF_CF, sf=0)
                a.stur(T0, CTX_REG, CTX_EFLAGS, size=8)
                a.and_i(T0, T0, EF_CF, sf=0)
                a.mrs_nzcv(T1)
                a.bfi(T1, T0, 29, 1)
                a.msr_nzcv(T1)
        self._maybe_mkflags(ins)

    def _emit_adcsbb(self, ins):
        a = self.asm
        m = ins.mnem
        dst, src = ins.ops
        sz = self._op_size(dst)
        if sz < 4:
            raise UnhandledInsn(ins, f"{m} size {sz}")
        sf = 1 if sz == 8 else 0
        # normalize arm C to the value adcs/sbcs needs:
        #   adc wants arm C = x86 CF, sbb wants arm C = !x86 CF (borrow).
        prod = self.arm_path.get(ins.addr)
        if prod is not None and "C" in FLAG_WRITERS.get(prod.mnem, ""):
            x86c = "cc" if prod.mnem in SUB_KIND else "cs"   # arm cond iff x86 CF=1
            if m == "sbb":
                x86c = INV[x86c]
            a.cset(T3, x86c, sf=0)
        else:
            a.ldur(T3, CTX_REG, CTX_EFLAGS, size=8)
            a.and_i(T3, T3, EF_CF, sf=0)
            if m == "sbb":
                a.eor_i(T3, T3, 1, sf=0)
        a.cmp(T3, 1, sf=0)                      # arm C := prepared carry-in
        self._load(ins, src, T1, as_size=sz)
        self._load(ins, dst, T0)
        if "A" in self.needed.get(ins.addr, set()) or ins.addr in self.mat:
            a.stur(T0, CTX_REG, CTX_A, size=8)
            a.stur(T1, CTX_REG, CTX_B, size=8)
        (a.adcs if m == "adc" else a.sbcs)(T0, T0, T1, sf)
        self._store(ins, dst, T0)
        self._stash_res(ins, T0)
        self._maybe_mkflags(ins)

    # -- moves / stack ----------------------------------------------------------
    def _emit_mov(self, ins):
        a = self.asm
        m = ins.mnem
        dst, src = ins.ops
        dreg = dst[0] == "r" and not (len(dst) > 3 and dst[3])
        sreg = src[0] == "r" and not (len(src) > 3 and src[3])
        if m == "mov":
            if dst[0] == "r" and src[0] == "i" and dst[2] == 8 and src[2] == 4:
                # C7 /0 form: the imm32 sign-extends into the 64-bit destination
                v = src[1]
                a.li(T0, v - (1 << 32) if v & 0x80000000 else v)
                self._store(ins, dst, T0)
                return
            if dreg and sreg and dst[2] == src[2] and dst[2] in (4, 8):
                if GMAP[dst[1]] != GMAP[src[1]]:
                    a.mov(GMAP[dst[1]], GMAP[src[1]], 1 if dst[2] == 8 else 0)
                return
            if dreg and src[0] == "i" and dst[2] in (4, 8):
                bits = dst[2] * 8
                a.li(GMAP[dst[1]], src[1] & ((1 << bits) - 1))
                return
            if dreg and src[0] == "m" and dst[2] in (4, 8) and self._op_size(src) == dst[2]:
                self._mem_addr(src[1], ADDR_T)
                a.ldr(GMAP[dst[1]], ADDR_T, 0, size=dst[2])    # 32-bit load zero-extends
                return
            if dst[0] == "m" and src[0] == "r" and not (len(src) > 3 and src[3]):
                sz = src[2]
                if sz in (1, 2, 4, 8) and self._op_size(dst) == sz:
                    self._mem_addr(dst[1], ADDR_T)
                    a.str(GMAP[src[1]], ADDR_T, 0, size=sz)
                    return
            self._load(ins, src, T0)
            self._store(ins, dst, T0)
        elif m == "movzx":
            if dreg and dst[2] in (4, 8):
                gd = GMAP[dst[1]]
                if src[0] == "r":
                    gs = GMAP[src[1]]
                    if len(src) > 3 and src[3]:
                        a.ubfx(gd, gs, 8, 8)
                    elif src[2] == 1:
                        a.uxtb(gd, gs)
                    elif src[2] == 2:
                        a.uxth(gd, gs)
                    else:
                        a.mov(gd, gs, sf=0)
                    return
                if src[0] == "m":
                    self._mem_addr(src[1], ADDR_T)
                    a.ldr(gd, ADDR_T, 0, size=self._op_size(src))
                    return
            self._load(ins, src, T0)
            self._store(ins, dst, T0)
        elif m == "movsx":
            if dreg and dst[2] in (4, 8):
                gd = GMAP[dst[1]]
                tsf = 1 if dst[2] == 8 else 0
                if src[0] == "r":
                    gs = GMAP[src[1]]
                    if len(src) > 3 and src[3]:
                        a.sbfx(gd, gs, 8, 8, sf=tsf)
                    elif src[2] == 1:
                        a.sxtb(gd, gs, sf=tsf)
                    elif src[2] == 2:
                        a.sxth(gd, gs, sf=tsf)
                    else:
                        a.sxtw(gd, gs)
                    return
                if src[0] == "m":
                    self._mem_addr(src[1], ADDR_T)
                    a.ldr(gd, ADDR_T, 0, size=self._op_size(src), signed=True, target_sf=tsf)
                    return
            if src[0] == "m":
                self._mem_addr(src[1], ADDR_T)
                a.ldr(T0, ADDR_T, 0, size=self._op_size(src), signed=True, target_sf=1)
            else:
                _, reg, osz = src[0], src[1], src[2]
                hi8 = len(src) > 3 and src[3]
                g = GMAP[reg]
                if hi8:
                    a.sbfx(T0, g, 8, 8)
                elif osz == 1:
                    a.sxtb(T0, g)
                elif osz == 2:
                    a.sxth(T0, g)
                else:
                    a.sxtw(T0, g)
            self._store(ins, dst, T0)
        elif m == "movsxd":
            if dreg and dst[2] == 8:
                gd = GMAP[dst[1]]
                if sreg:
                    a.sxtw(gd, GMAP[src[1]])
                    return
                if src[0] == "m":
                    self._mem_addr(src[1], ADDR_T)
                    a.ldr(gd, ADDR_T, 0, size=4, signed=True)
                    return
            self._load(ins, src, T0)
            a.sxtw(T0, T0)
            self._store(ins, dst, T0)
        else:
            raise UnhandledInsn(ins, m)

    def _emit_lea(self, ins):
        dst, src = ins.ops
        if dst[0] == "r" and not (len(dst) > 3 and dst[3]) and dst[2] in (4, 8):
            self._mem_addr(src[1], GMAP[dst[1]], 1 if dst[2] == 8 else 0)
            return
        self._mem_addr(src[1], T0)
        self._store(ins, dst, T0)

    def _emit_pushpop(self, ins):
        a = self.asm
        rsp = GMAP[4]
        m = ins.mnem
        if m == "push":
            op = ins.ops[0]
            if op[0] == "r" and self._op_size(op) == 8:
                a.str_pre(GMAP[op[1]], rsp, -8)     # stores rsp itself before the writeback
                return
            self._load(ins, op, T0, as_size=8)
            a.str_pre(T0, rsp, -8)
        elif m == "pop":
            op = ins.ops[0]
            # ldr with writeback must not reuse the base register as its target
            if op[0] == "r" and self._op_size(op) == 8 and op[1] != 4:
                a.ldr_post(GMAP[op[1]], rsp, 8)
                return
            a.ldr_post(T0, rsp, 8)
            self._store(ins, op, T0)
        elif m == "pushf":
            prod = self.arm_path.get(ins.addr)
            kind = self._producer_kind(prod) if prod is not None else None
            if kind is not None:
                self._mkflags(kind)
            a.ldur(T0, CTX_REG, CTX_EFLAGS, size=8)
            a.orr_i(T0, T0, 2, sf=0)
            a.orr_i(T0, T0, 0x200, sf=0)          # IF is always set in user mode
            a.str_pre(T0, rsp, -8)
        elif m == "popf":
            a.ldr_post(T0, rsp, 8)
            # arithmetic flags only; bits 1 and IF forced, reserved bits 3/5 cleared
            a.movz(T1, 0x202, 0, sf=0)
            for bit in (0, 2, 4, 6, 7, 11):
                a.ubfx(T2, T0, bit, 1, sf=0)
                a.bfi(T1, T2, bit, 1)
            a.mov(T0, T1)
            a.stur(T0, CTX_REG, CTX_EFLAGS, size=8)
            # reflect SF/ZF/CF/OF into NZCV (x86-polarity C: consumers treat popf as add-kind)
            a.ubfx(T1, T0, 7, 1)
            a.lsl(T1, T1, 3)                          # N
            a.ubfx(T2, T0, 6, 1)
            a.lsl(T2, T2, 2)
            a.orr_r(T1, T1, T2, sf=0)                 # Z
            a.ubfx(T2, T0, 0, 1)
            a.lsl(T2, T2, 1)
            a.orr_r(T1, T1, T2, sf=0)                 # C
            a.ubfx(T2, T0, 11, 1)
            a.orr_r(T1, T1, T2, sf=0)                 # V
            a.lsl(T1, T1, 28)
            a.msr_nzcv(T1)
        else:
            raise UnhandledInsn(ins, m)

    def _emit_xchg(self, ins):
        if ins.mnem != "xchg":
            raise UnhandledInsn(ins, f"{ins.mnem} needs atomics")
        d, s = ins.ops
        self._load(ins, d, T0)
        self._load(ins, s, T1)
        self._store(ins, d, T1)
        self._store(ins, s, T0)

    def _emit_conv(self, ins):
        a = self.asm
        m = ins.mnem
        if m == "cbtw":
            if ins.opsize:
                a.sxtb(T0, GMAP[0], sf=0)
                a.bfi(GMAP[0], T0, 0, 16)
            elif ins.rexw:
                a.sxtw(GMAP[0], GMAP[0])
            else:
                a.sxth(GMAP[0], GMAP[0], sf=0)
        elif m == "cwtd":
            if ins.opsize:
                a.sxth(T0, GMAP[0], sf=0)
                a.bfi(GMAP[2], T0, 0, 16)
            elif ins.rexw:
                a.asr(GMAP[2], GMAP[0], 63)
            else:
                a.asr(GMAP[2], GMAP[0], 31, sf=0)
        else:
            raise UnhandledInsn(ins, m)

    def _emit_shift(self, ins):
        a = self.asm
        m = ins.mnem
        dst, cnt = ins.ops
        sz = self._op_size(dst)
        sf = 1 if sz == 8 else 0
        width = sz * 8
        if m in ("rcl", "rcr"):
            raise UnhandledInsn(ins, m)
        need = self.needed.get(ins.addr, set())
        flaggy = bool(need) or ins.addr in self.mat
        need_c = "C" in need or ins.addr in self.mat
        need_v = "V" in need or ins.addr in self.mat
        if cnt[0] == "i":
            cval = (cnt[1] & 0x1F) if width < 64 else (cnt[1] & 0x3F)
            if cval == 0:
                return
            dreg = dst[0] == "r" and not (len(dst) > 3 and dst[3])
            if dreg and sz >= 4:
                # shift the guest register in place; T2 keeps the original for CF
                gd = GMAP[dst[1]]
                if flaggy:
                    a.mov(T2, gd, sf)
                if m in ("shl", "sal"):
                    a.lsl(gd, gd, cval, sf)
                elif m == "shr":
                    a.lsr(gd, gd, cval, sf)
                elif m == "sar":
                    a.asr(gd, gd, cval, sf)
                elif m == "ror":
                    a.ror(gd, gd, cval, sf)
                elif m == "rol":
                    a.ror(gd, gd, width - cval, sf)
                if flaggy:
                    a.tst_r(gd, gd, sf)
                    if need_c:
                        self._shift_cf_imm(ins, m, cval, width, res=gd)
                    if need_v:
                        self._shift_of_imm(m, cval, width, res=gd)
                        self._set_v(T3)
                self._stash_res(ins, gd)
                self._maybe_mkflags(ins)
                return
            if sz < 4:
                # 8/16-bit operand: work on the compact low bits of a 32-bit
                # register, truncate after each step and widen a copy for N/Z.
                mask = (1 << width) - 1
                sh = 32 - width
                self._load(ins, dst, T0)
                if m in ("rol", "ror"):
                    # count is masked to 5 bits; r == 0 leaves the value but still
                    # updates CF/OF on hardware, and rol uses r = width for that
                    r = cval % width
                    if m == "rol":
                        r = width - r
                    a.mov(T2, T0)
                    a.lsr(T3, T0, r, sf=0)
                    a.lsl(T0, T0, width - r, sf=0)
                    a.orr_r(T0, T0, T3, sf=0)
                    a.and_i(T0, T0, mask, sf=0)
                    self._store(ins, dst, T0)
                    if flaggy:
                        a.lsl(T3, T0, sh, sf=0)
                        a.tst_r(T3, T3, sf=0)
                        if need_c:
                            self._shift_cf_imm(ins, m, r, width, res=T0)
                        if need_v:
                            self._shift_of_imm(m, r, width, res=T0)
                            self._set_v(T3)
                    self._stash_res(ins, T0)
                    self._maybe_mkflags(ins)
                    return
                if m == "sar":
                    (a.sxtb if width == 8 else a.sxth)(T0, T0, sf=0)
                a.mov(T2, T0)
                if m in ("shl", "sal"):
                    a.lsl(T0, T0, cval, sf=0)
                elif m == "shr":
                    a.lsr(T0, T0, cval, sf=0)
                else:
                    a.asr(T0, T0, cval, sf=0)
                a.and_i(T0, T0, mask, sf=0)
                self._store(ins, dst, T0)
                if flaggy:
                    a.lsl(T3, T0, sh, sf=0)
                    a.tst_r(T3, T3, sf=0)
                    if need_c:
                        self._shift_cf_imm(ins, m, cval, width, res=T0)
                    if need_v:
                        self._shift_of_imm(m, cval, width, res=T0)
                        self._set_v(T3)
                self._stash_res(ins, T0)
                self._maybe_mkflags(ins)
                return
            self._load(ins, dst, T0)
            a.mov(T2, T0)  # original for CF
            if m in ("shl", "sal"):
                a.lsl(T0, T0, cval, sf)
            elif m == "shr":
                a.lsr(T0, T0, cval, sf)
            elif m == "sar":
                a.asr(T0, T0, cval, sf)
            elif m == "ror":
                a.ror(T0, T0, cval % width or width, sf)
            elif m == "rol":
                a.ror(T0, T0, width - (cval % width or width), sf)
            self._store(ins, dst, T0)
            if flaggy:
                res = GMAP[dst[1]] if dst[0] == "r" and self._op_size(dst) >= 4 else T0
                a.tst_r(res, res, sf)
                if need_c:
                    self._shift_cf_imm(ins, m, cval, width, res=res)
                if need_v:
                    self._shift_of_imm(m, cval, width, res=res)
                    self._set_v(T3)
            self._stash_res(ins, T0)
            self._maybe_mkflags(ins)
            return
        # variable count in cl
        dreg = dst[0] == "r" and not (len(dst) > 3 and dst[3])
        direct = dreg and sz >= 4
        small = sz < 4
        res = GMAP[dst[1]] if direct else T0
        orig = T2
        if direct:
            gd = GMAP[dst[1]]
            if flaggy:
                a.mov(T2, gd, sf)
        else:
            self._load(ins, dst, T0)
            if small and m == "sar":
                (a.sxtb if width == 8 else a.sxth)(T0, T0, sf=0)
            a.mov(T2, T0)
        a.mov(T1, GMAP[1], sf=0)
        cmask = 0x3F if width == 64 else 0x1F
        a.and_i(T1, T1, cmask, sf=0)
        skip = self._skip_lbl()
        a.cbz(T1, skip, sf=0)
        if small:
            mask = (1 << width) - 1
            sh = 32 - width
            if m in ("shl", "sal"):
                a.lslv(T0, T0, T1, sf=0)
                a.and_i(T0, T0, mask, sf=0)
            elif m == "shr":
                a.lsrv(T0, T0, T1, sf=0)
                a.and_i(T0, T0, mask, sf=0)
            elif m == "sar":
                a.asrv(T0, T0, T1, sf=0)
                a.and_i(T0, T0, mask, sf=0)
            else:                         # rol/ror within the low width bits
                a.and_i(T1, T1, width - 1, sf=0)
                if m == "rol":
                    a.movz(T3, width, 0, sf=0)
                    a.sub_r(T1, T3, T1, sf=0)   # rol k == ror (width - k)
                a.lsrv(T3, T0, T1, sf=0)
                a.movz(T2, width, 0, sf=0)
                a.sub_r(T2, T2, T1, sf=0)
                a.lslv(T0, T0, T2, sf=0)
                a.orr_r(T0, T0, T3, sf=0)
                a.and_i(T0, T0, mask, sf=0)
        else:
            if m in ("shl", "sal"):
                a.lslv(res, res, T1, sf)
            elif m == "shr":
                a.lsrv(res, res, T1, sf)
            elif m == "sar":
                a.asrv(res, res, T1, sf)
            elif m == "ror":
                a.rorv(res, res, T1, sf)
            elif m == "rol":
                a.movz(T3, width, 0, sf=0)
                a.sub_r(T3, T3, T1, sf=0)
                a.rorv(res, res, T3, sf)
        if not direct:
            self._store(ins, dst, T0)
        if flaggy:
            if small:
                a.lsl(T3, T0, sh, sf=0)
                a.tst_r(T3, T3, sf=0)
            else:
                a.tst_r(res, res, sf)
            if need_c:
                self._shift_cf_var(ins, m, width, res=res, orig=orig)
            if need_v:
                self._shift_of_var(m, width, res)
                self._set_v(T3)
        self._stash_res(ins, res)
        self._maybe_mkflags(ins)
        a.label(skip)

    def _set_cf(self, bit_reg):
        """Insert bit0 of bit_reg into arm C, keeping N/Z/V."""
        a = self.asm
        a.mrs_nzcv(GTMP)
        a.bfi(GTMP, bit_reg, 29, 1)
        a.msr_nzcv(GTMP)

    def _set_v(self, bit_reg):
        """Insert bit0 of bit_reg into arm V, keeping N/Z/C."""
        a = self.asm
        a.mrs_nzcv(GTMP)
        a.bfi(GTMP, bit_reg, 28, 1)
        a.msr_nzcv(GTMP)

    def _shift_of_imm(self, m, cval, width, res, orig=T2):
        """Leave x86 OF for a shift/rotate by immediate count in T3 (0 if undefined).
        orig (T2) must still hold the unshifted operand."""
        a = self.asm
        csf = 1 if width == 64 else 0
        top = width - 1
        if m == "sar" or (m == "shr" and cval != 1):
            a.movz(T3, 0, 0, sf=0)
            return
        if m in ("shl", "sal"):
            # OF = MSB(result) ^ CF, for every count (hardware behaviour)
            a.ubfx(T3, res, top, 1, sf=csf)
            if cval > width:
                a.movz(GTMP, 0, 0, sf=0)
            else:
                a.ubfx(GTMP, orig, width - cval, 1, sf=csf)   # last bit shifted out
            a.eor_r(T3, T3, GTMP, sf=0)
        elif m == "shr":
            a.ubfx(T3, orig, top, 1, sf=csf)      # MSB of the original operand
        elif m == "ror":
            a.ubfx(T3, res, top, 1, sf=csf)       # MSB(result) ^ next MSB
            a.ubfx(GTMP, res, top - 1, 1, sf=csf)
            a.eor_r(T3, T3, GTMP, sf=0)
        else:                                   # rol: MSB(res) ^ CF (= res bit 0)
            a.ubfx(T3, res, top, 1, sf=csf)
            a.ubfx(GTMP, res, 0, 1, sf=0)
            a.eor_r(T3, T3, GTMP, sf=0)

    def _shift_of_var(self, m, width, res):
        """OF for a count-in-CL shift/rotate (count in T1).\n
        Shifts: defined for count 1 only, else 0. Rotates: the hardware keeps\n
        applying the count-1 formula for any count."""
        a = self.asm
        csf = 1 if width == 64 else 0
        if m in ("shl", "sal"):
            # OF = MSB(result) ^ CF for every count; CF = orig bit (width - count)
            a.movz(T3, width, 0, sf=0)
            a.sub_r(T3, T3, T1, sf=0)
            a.lsrv(T3, T2, T3, sf=csf)
            a.and_i(T3, T3, 1, sf=0)
            a.ubfx(GTMP, res, width - 1, 1, sf=csf)
            a.eor_r(T3, T3, GTMP, sf=0)
            return
        self._shift_of_imm(m, 1, width, res)
        if m in ("shr", "sar"):
            a.sub(T2, T1, 1, sf=0)
            skip = self._skip_lbl()
            a.cbz(T2, skip, sf=0)
            a.movz(T3, 0, 0, sf=0)
            a.label(skip)

    def _shift_cf_imm(self, ins, m, cval, width, res=T0):
        a = self.asm
        csf = 1 if width == 64 else 0           # 64-bit shifts read bits 32..63 too
        if cval > width and m in ("shl", "sal", "shr"):
            a.movz(T3, 0, 0, sf=0)
        elif m in ("shl", "sal"):
            # cval == width -> bit 0 (only possible for 8/16-bit operands)
            a.ubfx(T3, T2, width - cval, 1, sf=csf)
        elif m in ("shr", "sar"):
            # T2 is zero-extended for shr and sign-extended for sar
            a.ubfx(T3, T2, cval - 1, 1, sf=csf)
        elif m == "rol":
            a.and_i(T3, res, 1, sf=0)           # CF = result bit 0 for both widths
        elif m == "ror":
            a.ubfx(T3, res, width - 1, 1, sf=csf)
        self._set_cf(T3)

    def _shift_cf_var(self, ins, m, width, res=T0, orig=T2):
        a = self.asm
        csf = 1 if width == 64 else 0
        # count in T1, original in orig, result in res
        if m in ("shl", "sal"):
            a.movz(T3, width, 0, sf=0)
            a.sub_r(T3, T3, T1, sf=0)
            a.lsrv(T3, orig, T3, sf=csf)
        elif m in ("shr", "sar"):
            a.sub(T3, T1, 1, sf=0)
            a.lsrv(T3, orig, T3, sf=csf)
        elif m == "rol":
            a.mov(T3, res, sf=0)
        elif m == "ror":
            a.lsr(T3, res, width - 1, sf=csf)
        a.and_i(T3, T3, 1, sf=0)
        self._set_cf(T3)

    def _emit_mul(self, ins):
        a = self.asm
        m = ins.mnem
        need = self.needed.get(ins.addr, set())
        if m == "imul" and len(ins.ops) >= 2:
            dst, src = ins.ops[0], ins.ops[1]
            sz = self._op_size(dst)
            sf = 1 if sz == 8 else 0
            self._load(ins, src, T0)
            if len(ins.ops) > 2:
                a.li(T1, ins.ops[2][1])
            else:
                self._load(ins, dst, T1)
            need_cv = "C" in need or "V" in need or ins.addr in self.mat
            if sf:
                if need_cv:
                    a.smulh(T2, T1, T0)          # high half from the original operands
                a.mul(T0, T1, T0, sf)
            elif need_cv:
                a.smaddl(T2, T1, T0, 31)         # full 64-bit signed product
                a.mov(T0, T2, sf=0)              # low 32 bits, zero-extended
                a.asr(T2, T2, 32)                # high 32 bits
            else:
                a.mul(T0, T1, T0, sf)
            self._store(ins, dst, T0)
            if need_cv:
                # CF=OF = (high half of product != sign extension of result)
                res = GMAP[dst[1]] if dst[0] == "r" else T0
                a.asr(T3, res, 63 if sf else 31, sf)
                a.cmp_r(T2, T3, sf)          # eq -> no overflow -> C=V=0
                a.cset(T3, "eq", sf=0)
                a.eor_i(T3, T3, 1, sf=0)     # T3 = overflow
                a.mrs_nzcv(GTMP)
                a.and_i(GTMP, GTMP, 0xC0000000)   # keep N,Z
                a.bfi(GTMP, T3, 28, 1)            # V
                a.bfi(GTMP, T3, 29, 1)            # C
                a.msr_nzcv(GTMP)
                self._maybe_mkflags(ins)
            return
        if m in ("mul", "imul") and len(ins.ops) == 1:
            src = ins.ops[0]
            sz = self._op_size(src)
            if sz == 8:
                self._load(ins, src, T0)
                (a.umulh if m == "mul" else a.smulh)(GMAP[2], GMAP[0], T0)
                a.mul(GMAP[0], GMAP[0], T0)
            elif sz == 4:
                self._load(ins, src, T0)
                (a.umaddl if m == "mul" else a.smaddl)(T1, GMAP[0], T0, 31)
                a.mov(GMAP[0], T1, sf=0)
                a.lsr(GMAP[2], T1, 32)
            else:
                raise UnhandledInsn(ins, f"{m} size {sz}")
            if "C" in need or "V" in need or ins.addr in self.mat:
                res = GMAP[2]
                a.cmp(res, 0, 1 if sz == 8 else 0)
                a.cset(T3, "ne", sf=0)
                a.mrs_nzcv(GTMP)
                a.and_i(GTMP, GTMP, 0xC0000000)
                a.bfi(GTMP, T3, 28, 1)
                a.bfi(GTMP, T3, 29, 1)
                a.msr_nzcv(GTMP)
                self._maybe_mkflags(ins)
            return
        if m in ("div", "idiv") and len(ins.ops) == 1:
            src = ins.ops[0]
            sz = self._op_size(src)
            if sz != 4:
                raise UnhandledInsn(ins, f"{m} size {sz} (128-bit dividend)")
            self._load(ins, src, T1)
            if m == "idiv":
                a.sxtw(T1, T1)
            ok = self._skip_lbl()
            a.cbnz(T1, ok, sf=1)
            a.brk(0xD1)
            a.label(ok)
            # dividend = edx:eax
            a.mov(T0, GMAP[0], sf=0)
            a.orr_r(T0, T0, GMAP[2], sf=1, shift=0, imm6=32)
            (a.udiv if m == "div" else a.sdiv)(T2, T0, T1, sf=1)
            a.msub(T3, T2, T1, T0, sf=1)
            a.mov(GMAP[0], T2, sf=0)
            a.mov(GMAP[2], T3, sf=0)
            return
        raise UnhandledInsn(ins, f"{m} form")

    # -- string ops --------------------------------------------------------------
    def _emit_str(self, ins):
        a = self.asm
        m = ins.mnem
        sz = ins.strsize or 8
        if ins.rep == "f2" and m not in ("scas", "cmps"):
            raise UnhandledInsn(ins, "repne on non-compare string op")
        if m in ("movs", "stos"):
            self._emit_movs_stos(ins, sz)
        elif m in ("scas", "cmps"):
            self._emit_scas_cmps(ins, sz)
        else:
            raise UnhandledInsn(ins, m)

    def _emit_movs_stos(self, ins, sz):
        a = self.asm
        rsi, rdi, rcx = GMAP[6], GMAP[7], GMAP[1]
        if ins.mnem == "movs":
            load_src, store_dst = rsi, rdi
        else:
            load_src, store_dst = None, rdi
        rep = ins.rep == "f3"
        top = self._skip_lbl()
        done = self._skip_lbl()
        if rep:
            a.cbz(rcx, done)
        a.label(top)
        if ins.mnem == "movs":
            a.ldr(T0, load_src, 0, size=sz)
            a.add(load_src, load_src, sz)
        else:
            op = ("r", 0, sz)
            self._load(ins, op, T0)
        a.str(T0, store_dst, 0, size=sz)
        a.add(store_dst, store_dst, sz)
        if rep:
            a.sub(rcx, rcx, 1)
            a.cbnz(rcx, top)
        a.label(done)

    def _emit_scas_cmps(self, ins, sz):
        a = self.asm
        rsi, rdi, rcx = GMAP[6], GMAP[7], GMAP[1]
        rep = ins.rep  # f3 = repe/repz, f2 = repne
        need = self.needed.get(ins.addr, set())
        stash_ab = "A" in need or ins.addr in self.mat
        stash_res = "P" in need or stash_ab
        in_mat = ins.addr in self.mat
        top = self._skip_lbl()
        done = self._skip_lbl()
        if rep:
            a.cbz(rcx, done)
            a.label(top)
        if ins.mnem == "scas":
            a.ldr(T0, rdi, 0, size=sz)
            a.add(rdi, rdi, sz)
            a.mov(T1, GMAP[0], sf=0 if sz < 8 else 1)
            if stash_res:
                a.sub_r(T2, T1, T0, 1)
                a.stur(T2, CTX_REG, CTX_RES, size=8)
            if stash_ab:
                a.stur(T1, CTX_REG, CTX_A, size=8)
                a.stur(T0, CTX_REG, CTX_B, size=8)
            if sz < 8:
                sh = 32 - sz * 8
                a.lsl(T0, T0, sh, sf=0)
                a.lsl(T1, T1, sh, sf=0)
            a.subs_r(31, T1, T0, 0 if sz < 8 else 1)
        else:
            a.ldr(T0, rsi, 0, size=sz)
            a.add(rsi, rsi, sz)
            a.ldr(T1, rdi, 0, size=sz)
            a.add(rdi, rdi, sz)
            if stash_res:
                a.sub_r(T2, T0, T1, 1)
                a.stur(T2, CTX_REG, CTX_RES, size=8)
            if stash_ab:
                a.stur(T0, CTX_REG, CTX_A, size=8)
                a.stur(T1, CTX_REG, CTX_B, size=8)
            if sz < 8:
                sh = 32 - sz * 8
                a.lsl(T0, T0, sh, sf=0)
                a.lsl(T1, T1, sh, sf=0)
            a.subs_r(31, T0, T1, 0 if sz < 8 else 1)
        if in_mat:
            # arm C stays borrow-polarity (sub-kind) so in-block arm consumers stay valid
            self._mkflags(1, _flag_mask("NZCVPA"))
        if rep:
            a.sub(rcx, rcx, 1)
            a.cbz(rcx, done)
            a.bcond("eq" if rep == "f3" else "ne", top)
            a.label(done)

    # -- control flow ------------------------------------------------------------
    def _emit_branch(self, ins):
        a = self.asm
        if ins.cc == "al":
            op = ins.ops[0]
            if op[0] == "a":
                a.b(self._target_lbl(op[1]))
            else:
                self._load(ins, op, ADDR_T, as_size=8)
                a.b("rt_dispatch")
            return
        if ins.cc == "jcxz":
            # default address size is 64 (RCX); a 67 prefix selects ECX
            a.cbz(GMAP[1], self._target_lbl(ins.ops[0][1]), sf=0 if ins.addrsize else 1)
            return
        if ins.cc in ("loop", "loope", "loopne"):
            asf = 0 if ins.addrsize else 1      # 67 prefix: 32-bit counter (ECX)
            if ins.cc == "loop":
                a.sub(GMAP[1], GMAP[1], 1, asf)
                a.cbnz(GMAP[1], self._target_lbl(ins.ops[0][1]), asf)
                return
            # loope/loopne test ZF before rcx is decremented (NZCV is not touched)
            prod = self.arm_path.get(ins.addr)
            if prod is not None and "Z" in FLAG_WRITERS.get(prod.mnem, ""):
                a.cset(T3, "eq" if ins.cc == "loope" else "ne", sf=0)
            else:
                a.ldr(T3, CTX_REG, CTX_EFLAGS, size=4)
                a.ubfx(T3, T3, 6, 1, sf=0)
                if ins.cc == "loopne":
                    a.eor_i(T3, T3, 1, sf=0)
            a.sub(GMAP[1], GMAP[1], 1, asf)
            skip = self._skip_lbl()
            a.cbz(GMAP[1], skip, asf)
            a.cbnz(T3, self._target_lbl(ins.ops[0][1]), sf=0)
            a.label(skip)
            return
        self._emit_jcc(ins)

    def _emit_call(self, ins):
        a = self.asm
        a.li(T0, ins.addr + ins.size)
        a.str_pre(T0, GMAP[4], -8)
        op = ins.ops[0]
        if op[0] == "a" and op[1] in self.by_addr:
            a.b(self._lbl(op[1]))
        else:
            self._load(ins, op, ADDR_T)
            a.b("rt_dispatch")

    def _emit_ret(self, ins):
        a = self.asm
        a.ldr_post(ADDR_T, GMAP[4], 8)
        if ins.ops and ins.ops[0][0] == "i":
            a.add(GMAP[4], GMAP[4], ins.ops[1] & 0xFFFF)
        a.b("rt_dispatch")

    def _emit_leave(self, ins):
        a = self.asm
        a.mov(GMAP[4], GMAP[5])
        a.ldr_post(GMAP[5], GMAP[4], 8)

    # -- legacy SSE / SSE2 -------------------------------------------------------
    def _sse_src(self, ins, op, size):
        """Host vector register holding an SSE source operand; memory loads into VTMP."""
        a = self.asm
        if op[0] == "v":
            return XMM_BASE + op[1]
        if op[0] == "m":
            self._mem_addr(op[1], ADDR_T)
            a.ldr_v(VTMP, ADDR_T, 0, size=size)
            return VTMP
        raise UnhandledInsn(ins, f"sse source {op}")

    def _emit_sse_move(self, ins):
        a = self.asm
        m = ins.mnem
        dst, src = ins.ops[0], ins.ops[1]
        if m in ("movups", "movupd", "movaps", "movapd", "movdqa", "movdqu"):
            if dst[0] == "v":
                vd = XMM_BASE + dst[1]
                if src[0] == "v":
                    a.neon_mov(vd, XMM_BASE + src[1])
                else:
                    self._mem_addr(src[1], ADDR_T)
                    a.ldr_v(vd, ADDR_T, 0, size=16)
            else:
                self._mem_addr(dst[1], ADDR_T)
                a.str_v(XMM_BASE + src[1], ADDR_T, 0, size=16)
            return
        if m in ("movss", "movsd"):
            size = 8 if m == "movsd" else 4
            if dst[0] == "v" and src[0] in ("v", "m"):
                vd = XMM_BASE + dst[1]
                if src[0] == "v":
                    a.ins_elem(vd, XMM_BASE + src[1], size=size)
                else:
                    self._mem_addr(src[1], ADDR_T)
                    a.ldr_v(vd, ADDR_T, 0, size=size)  # memory load zeroes bits 127:size*8
                return
            if dst[0] == "m":
                self._mem_addr(dst[1], ADDR_T)
                a.str_v(XMM_BASE + src[1], ADDR_T, 0, size=size)
                return
            raise UnhandledInsn(ins, f"move form {dst} {src}")
        # movd / movq with GPR or memory, then the 64-bit XMM-to-XMM/load/store forms.
        if dst[0] == "v" and src[0] in ("r", "m"):
            size = self._op_size(src)
            if size not in (4, 8):
                raise UnhandledInsn(ins, f"movd/q GPR size {size}")
            self._load(ins, src, T0)
            if size == 4:
                a.fmov_s_from_w(XMM_BASE + dst[1], T0)
            else:
                a.fmov_d_from_x(XMM_BASE + dst[1], T0)
            return
        if dst[0] in ("r", "m") and src[0] == "v":
            size = self._op_size(dst)
            if size not in (4, 8):
                raise UnhandledInsn(ins, f"movd/q GPR store size {size}")
            if size == 4:
                a.fmov_w_from_s(T0, XMM_BASE + src[1])
            else:
                a.fmov_x_from_d(T0, XMM_BASE + src[1])
            self._store(ins, dst, T0)
            return
        if dst[0] == "v" and src[0] == "v":
            a.fmov_d(XMM_BASE + dst[1], XMM_BASE + src[1])  # MOVQ xmm,xmm clears bits 127:64
            return
        raise UnhandledInsn(ins, f"movd/q form {dst} {src}")

    def _emit_sse_shift(self, ins, dstv, ops):
        a = self.asm
        m = ins.mnem
        count = ops[1][1] & 0xFF
        if count == 0:
            return
        if m in ("psrldq", "pslldq"):
            if count >= 16:
                a.movi_zero(dstv)
                return
            a.movi_zero(VTMP2)
            if m == "psrldq":
                a.ext(dstv, dstv, VTMP2, count)
            else:
                a.ext(dstv, VTMP2, dstv, 16 - count)
            return
        kind, shape = SSE_SHIFT_INFO[m]
        width = NEON_ESIZE[shape]
        if count >= width:
            if kind == "shl":
                a.movi_zero(dstv)
                return
            count = width
        if kind == "shl":
            a.neon_shl(dstv, dstv, count, shape)
        elif kind == "ushr":
            a.neon_ushr(dstv, dstv, count, shape)
        else:
            a.neon_sshr(dstv, dstv, count, shape)

    def _emit_sse_float(self, ins, dstv, src):
        a = self.asm
        suffix = ins.mnem[-2:]
        stem = ins.mnem[:-2]
        if suffix in ("ps", "pd"):
            dbl = suffix == "pd"
            srcv = self._sse_src(ins, src, 16)
            if stem == "sqrt":
                a.fsqrt_v(dstv, srcv, dbl)
                # x86 invalid sqrt returns the negative QNaN indefinite; NEON gives +QNaN
                a.movi_zero(VTMP3)
                a.fcmgt_v(VTMP2, VTMP3, srcv, dbl)      # 0 > src: negative, not NaN
                self._vconst(VTMP7, struct.pack("<2d" if dbl else "<4f", *( [-float("nan")] * (2 if dbl else 4) )))
                a.neon_bsl(VTMP2, VTMP7, dstv)
                a.neon_mov(dstv, VTMP2)
            else:
                getattr(a, f"f{stem}_v")(dstv, dstv, srcv, dbl)
            return
        dbl = suffix == "sd"
        size = 8 if dbl else 4
        srcv = self._sse_src(ins, src, size)
        if stem == "sqrt":
            a.fsqrt_s(VTMP, srcv, dbl)
            lbl_ok = self._skip_lbl()
            a.movi_zero(VTMP3)
            a.fcmp_s(srcv, VTMP3, dbl)
            a.bcond("pl", lbl_ok)                  # not negative (incl. NaN): keep fsqrt result
            a.li(T0, 0xFFF8000000000000 if dbl else 0xFFC00000)
            a.neon_ins_gpr(VTMP, T0, size, 0)
            a.label(lbl_ok)
        else:
            getattr(a, f"f{stem}_s")(VTMP, dstv, srcv, dbl)
        a.ins_elem(dstv, VTMP, size=size)       # legacy scalar ops preserve bits 127:32|64

    def _emit_pshufd(self, ins, dstv, src, imm):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        idx = bytearray()
        for lane in range(4):
            sel = (imm >> (2 * lane)) & 3
            idx += bytes((4 * sel, 4 * sel + 1, 4 * sel + 2, 4 * sel + 3))
        a.li(T0, int.from_bytes(idx[:8], "little"))
        a.fmov_d_from_x(VTMP2, T0)              # low 64 bits of the byte index vector
        a.li(T1, int.from_bytes(idx[8:], "little"))
        a.ins_gpr_d(VTMP2, T1, lane=1)
        a.tbl(dstv, srcv, VTMP2)

    # -- extended SIMD (SSE2/SSE3/SSSE3/SSE4.1) helpers --
    def _vconst(self, vd, data):
        """Load a 16-byte little-endian constant into vector register vd (clobbers T0)."""
        a = self.asm
        lo = int.from_bytes(data[:8], "little")
        hi = int.from_bytes(data[8:], "little")
        if lo == 0 and hi == 0:
            a.movi_zero(vd)
            return
        a.li(T0, lo)
        a.fmov_d_from_x(vd, T0)
        if hi:
            a.li(T0, hi)
            a.ins_gpr_d(vd, T0, lane=1)

    def _sse_blend_mask(self, outv, keepv, takev, maskbytes):
        """outv = maskbytes ? takev : keepv (byte-mask in VTMP2)."""
        a = self.asm
        self._vconst(VTMP2, maskbytes)
        a.neon_bsl(VTMP2, takev, keepv)
        a.neon_mov(outv, VTMP2)

    def _emit_half_move(self, ins):
        a = self.asm
        m = ins.mnem
        dst, src = ins.ops
        if dst[0] == "v":
            vd = XMM_BASE + dst[1]
            if src[0] != "m":
                raise UnhandledInsn(ins, f"{m} register source")
            self._mem_addr(src[1], ADDR_T)
            a.ldr_v(VTMP, ADDR_T, 0, size=8)
            a.ins_elem(vd, VTMP, size=8, dst_lane=0 if m.startswith("movl") else 1)
            return
        if dst[0] == "m":
            sv = XMM_BASE + src[1]
            self._mem_addr(dst[1], ADDR_T)
            if m.startswith("movl"):
                a.str_v(sv, ADDR_T, 0, size=8)
            else:
                a.ext(VTMP, sv, sv, 8)
                a.str_v(VTMP, ADDR_T, 0, size=8)
            return
        raise UnhandledInsn(ins, f"{m} form {dst} {src}")

    def _emit_simd_cc(self, ins, dstv, src):
        """comiss/ucomiss/comisd/ucomisd: write x86 ZF/PF/CF to ctx EFLAGS."""
        a = self.asm
        dbl = ins.mnem.endswith("sd")
        srcv = self._sse_src(ins, src, 8 if dbl else 4)
        a.fcmp_s(dstv, srcv, dbl)
        a.cset(T0, "eq", sf=0)
        a.cset(T1, "vs", sf=0)
        a.cset(T2, "cc", sf=0)
        a.orr_r(T0, T0, T1, sf=0)          # ZF = equal or unordered
        a.orr_r(T2, T2, T1, sf=0)          # CF = unordered or less-than
        a.lsl(T0, T0, 6, sf=0)             # ZF at bit 6
        a.lsl(T1, T1, 2, sf=0)             # PF at bit 2
        a.orr_r(T0, T0, T1, sf=0)
        a.orr_r(T0, T0, T2, sf=0)
        a.stur(T0, CTX_REG, CTX_EFLAGS, size=4)
        # parity consumers read ctx.res: 1 (odd) for PF=0, 0 (even) for PF=1
        a.ubfx(T1, T0, 2, 1)
        a.eor_i(T1, T1, 1, sf=0)
        a.stur(T1, CTX_REG, CTX_RES, size=8)

    def _emit_ptest(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_mov(VTMP3, srcv)            # keep src when a memory load used VTMP
        a.neon_and(VTMP, dstv, VTMP3)
        a.neon_umaxv(VTMP2, VTMP, "16b")
        a.neon_umov(T0, VTMP2, 1, 0)
        a.neon_bic(VTMP, VTMP3, dstv)      # src & ~dst
        a.neon_umaxv(VTMP2, VTMP, "16b")
        a.neon_umov(T1, VTMP2, 1, 0)
        a.cmp(T0, 0, sf=0)
        a.cset(T2, "eq", sf=0)
        a.lsl(T2, T2, 6, sf=0)             # ZF
        a.cmp(T1, 0, sf=0)
        a.cset(T3, "eq", sf=0)             # CF
        a.orr_r(T2, T2, T3, sf=0)
        a.stur(T2, CTX_REG, CTX_EFLAGS, size=4)
        a.li(T3, 1)                        # PF is cleared: odd parity for ctx.res
        a.stur(T3, CTX_REG, CTX_RES, size=8)

    def _emit_fp_cmp(self, ins, dstv, src):
        """cmpps/cmppd/cmpss/cmpsd with the eight legacy predicates."""
        a = self.asm
        m = ins.mnem
        packed = m[-2:] in ("ps", "pd")
        dbl = m[-1] == "d"
        pred = ins.ops[2][1] & 7
        srcv = self._sse_src(ins, src, 16 if packed else (8 if dbl else 4))
        if pred == 0:      # EQ
            a.fcmeq_v(VTMP2, dstv, srcv, dbl)
        elif pred == 1:    # LT: dst < src == src > dst
            a.fcmgt_v(VTMP2, srcv, dstv, dbl)
        elif pred == 2:    # LE: dst <= src == src >= dst
            a.fcmge_v(VTMP2, srcv, dstv, dbl)
        elif pred == 3:    # UNORD: !(dst == dst && src == src)
            a.fcmeq_v(VTMP2, dstv, dstv, dbl)
            a.fcmeq_v(VTMP3, srcv, srcv, dbl)
            a.neon_and(VTMP2, VTMP2, VTMP3)
            a.neon_not(VTMP2, VTMP2)
        elif pred == 4:    # NEQ: !(dst == src)
            a.fcmeq_v(VTMP2, dstv, srcv, dbl)
            a.neon_not(VTMP2, VTMP2)
        elif pred == 5:    # NLT: !(src > dst)
            a.fcmgt_v(VTMP2, srcv, dstv, dbl)
            a.neon_not(VTMP2, VTMP2)
        elif pred == 6:    # NLE: !(src >= dst)
            a.fcmge_v(VTMP2, srcv, dstv, dbl)
            a.neon_not(VTMP2, VTMP2)
        else:              # ORD: dst == dst && src == src
            a.fcmeq_v(VTMP2, dstv, dstv, dbl)
            a.fcmeq_v(VTMP3, srcv, srcv, dbl)
            a.neon_and(VTMP2, VTMP2, VTMP3)
        if packed:
            a.neon_mov(dstv, VTMP2)
        else:
            a.ins_elem(dstv, VTMP2, size=8 if dbl else 4)

    def _emit_fp_minmax(self, ins, dstv, src):
        a = self.asm
        m = ins.mnem
        is_max = m.startswith("max")
        dbl = m[-1] == "d"
        packed = m[-2:] in ("ps", "pd")
        srcv = self._sse_src(ins, src, 16 if packed else (8 if dbl else 4))
        if is_max:
            a.fcmgt_v(VTMP2, dstv, srcv, dbl)   # dst > src (ordered)
        else:
            a.fcmgt_v(VTMP2, srcv, dstv, dbl)   # src > dst (ordered)
        a.neon_bsl(VTMP2, dstv, srcv)           # mask ? dst : src
        if packed:
            a.neon_mov(dstv, VTMP2)
        else:
            a.ins_elem(dstv, VTMP2, size=8 if dbl else 4)

    def _emit_f2i_vec(self, ins, dstv, src, round_):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        if srcv == VTMP:
            a.neon_mov(VTMP7, srcv)        # preserve memory source across the convert
            srcv = VTMP7
        (a.neon_fcvtns if round_ else a.neon_fcvtzs)(VTMP, srcv, False)
        self._vconst(VTMP2, struct.pack("<4f", 2147483648.0, 2147483648.0, 2147483648.0, 2147483648.0))
        self._vconst(VTMP3, struct.pack("<4f", -2147483648.0, -2147483648.0, -2147483648.0, -2147483648.0))
        a.fcmgt_v(VTMP4, VTMP2, srcv, False)    # 2^31 > x
        a.fcmge_v(VTMP5, srcv, VTMP3, False)    # x >= -2^31
        a.fcmeq_v(VTMP6, srcv, srcv, False)     # x is not NaN
        a.neon_and(VTMP4, VTMP4, VTMP5)
        a.neon_and(VTMP4, VTMP4, VTMP6)
        self._vconst(VTMP7, struct.pack("<4I", 0x80000000, 0x80000000, 0x80000000, 0x80000000))
        a.neon_bsl(VTMP4, VTMP, VTMP7)          # valid ? converted : indefinite
        a.neon_mov(dstv, VTMP4)

    def _emit_f2i_pd(self, ins, dstv, src, round_):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        (a.neon_fcvtns if round_ else a.neon_fcvtzs)(VTMP2, srcv, True)
        self._vconst(VTMP3, struct.pack("<2q", -2147483648, -2147483648))
        self._vconst(VTMP4, struct.pack("<2q", 2147483648, 2147483648))
        a.fcmeq_v(VTMP5, srcv, srcv, True)
        a.neon_cmge(VTMP6, VTMP2, VTMP3, "2d")
        a.neon_cmgt(VTMP7, VTMP4, VTMP2, "2d")
        a.neon_and(VTMP6, VTMP6, VTMP7)
        a.neon_and(VTMP6, VTMP6, VTMP5)
        a.neon_xtn(VTMP, VTMP2, 2)              # .2s narrow
        a.neon_xtn(VTMP6, VTMP6, 2)
        self._vconst(VTMP7, struct.pack("<4I", 0x80000000, 0x80000000, 0, 0))
        a.neon_bsl(VTMP6, VTMP, VTMP7)
        a.neon_mov(dstv, VTMP6)

    def _emit_f2i_scalar(self, ins, dst_gpr, sf):
        a = self.asm
        m = ins.mnem
        dbl = m in ("cvtsd2si", "cvttsd2si")
        trunc = m.startswith("cvtt")
        srcv = self._sse_src(ins, ins.ops[1], 8 if dbl else 4)
        lbl_bad, lbl_done = self._skip_lbl(), self._skip_lbl()
        a.fcmp_s(srcv, srcv, dbl)
        a.bcond("vs", lbl_bad)                   # NaN / unordered -> indefinite
        if sf:
            if trunc:
                (a.fcvtzs_x_d if dbl else a.fcvtzs_x_s)(T0, srcv)
            else:
                (a.fcvtns_x_d if dbl else a.fcvtns_x_s)(T0, srcv)
            # negative overflow already saturates to INT64_MIN (the x86 indefinite)
            if dbl:
                bits = struct.unpack("<Q", struct.pack("<d", 9223372036854775808.0))[0]
                a.li(T1, bits)
                a.fmov_d_from_x(VTMP2, T1)
            else:
                bits = struct.unpack("<I", struct.pack("<f", 9223372036854775808.0))[0]
                a.li(T1, bits)
                a.fmov_s_from_w(VTMP2, T1)
            a.fcmp_s(srcv, VTMP2, dbl)
            a.bcond("ge", lbl_bad)              # x >= 2^63 -> indefinite
            a.b(lbl_done)
            a.label(lbl_bad)
            a.li(T0, 1 << 63)
            a.label(lbl_done)
            a.mov(dst_gpr, T0, sf=1)
            return
        if trunc:
            (a.fcvtzs_x_d if dbl else a.fcvtzs_x_s)(T0, srcv)
        else:
            (a.fcvtns_x_d if dbl else a.fcvtns_x_s)(T0, srcv)
        a.li(T1, (1 << 64) - 0x80000000)
        a.cmp_r(T0, T1)
        a.bcond("lt", lbl_bad)                   # < -2^31
        a.li(T1, 0x7FFFFFFF)
        a.cmp_r(T0, T1)
        a.bcond("gt", lbl_bad)                   # > 2^31 - 1
        a.b(lbl_done)
        a.label(lbl_bad)
        a.movz(T0, 0x8000, 1, sf=0)              # 0x80000000 (integer indefinite)
        a.label(lbl_done)
        a.mov(dst_gpr, T0, sf=0)                 # 32-bit write zero-extends

    def _emit_cvt(self, ins, dstv):
        a = self.asm
        m = ins.mnem
        src = ins.ops[1]
        if m == "cvtps2pd":
            srcv = self._sse_src(ins, src, 8)
            a.neon_fcvtl(VTMP2, srcv, True)      # single -> double, low 2 lanes
            a.neon_mov(dstv, VTMP2)
        elif m == "cvtpd2ps":
            srcv = self._sse_src(ins, src, 16)
            a.neon_fcvtn(dstv, srcv, True)
        elif m == "cvtdq2pd":
            srcv = self._sse_src(ins, src, 8)
            a.neon_sshll(VTMP2, srcv, "2d", 0)
            a.neon_scvtf(VTMP2, VTMP2, True)
            a.neon_mov(dstv, VTMP2)
        elif m == "cvtdq2ps":
            srcv = self._sse_src(ins, src, 16)
            a.neon_scvtf(dstv, srcv, False)
        elif m == "cvtps2dq":
            self._emit_f2i_vec(ins, dstv, src, True)
        elif m == "cvttps2dq":
            self._emit_f2i_vec(ins, dstv, src, False)
        elif m == "cvtpd2dq":
            self._emit_f2i_pd(ins, dstv, src, True)
        elif m == "cvttpd2dq":
            self._emit_f2i_pd(ins, dstv, src, False)
        elif m == "cvtss2sd":
            srcv = self._sse_src(ins, src, 4)
            a.fcvt_d_s(VTMP2, srcv)
            a.ins_elem(dstv, VTMP2, size=8)
        elif m == "cvtsd2ss":
            srcv = self._sse_src(ins, src, 8)
            a.fcvt_s_d(VTMP2, srcv)
            a.ins_elem(dstv, VTMP2, size=4)
        elif m in ("cvtsi2ss", "cvtsi2sd"):
            dbl = m == "cvtsi2sd"
            size = self._op_size(src)
            if size not in (4, 8):
                raise UnhandledInsn(ins, f"{m} source size {size}")
            self._load(ins, src, T0)
            if dbl:
                (a.scvtf_d_x if size == 8 else a.scvtf_d_w)(VTMP2, T0)
            else:
                (a.scvtf_s_x if size == 8 else a.scvtf_s_w)(VTMP2, T0)
            a.ins_elem(dstv, VTMP2, size=8 if dbl else 4)
        else:
            raise UnhandledInsn(ins, f"cvt {m}")

    def _emit_round(self, ins, dstv, src, imm, packed, dbl):
        a = self.asm
        mode = imm & 3
        if imm & 4:
            mode = 0                    # MXCSR.RC assumed round-to-nearest-even
        size = 16 if packed else (8 if dbl else 4)
        srcv = self._sse_src(ins, src, size)
        vfn = {0: "neon_frintn", 1: "neon_frintm", 2: "neon_frintp", 3: "neon_frintz"}[mode]
        if packed:
            getattr(a, vfn)(dstv, srcv, dbl)
        else:
            sfn = {0: "frintn_s", 1: "frintm_s", 2: "frintp_s", 3: "frintz_s"}[mode]
            getattr(a, sfn)(VTMP2, srcv, dbl)
            a.ins_elem(dstv, VTMP2, size=size)

    def _emit_extract(self, ins):
        a = self.asm
        m = ins.mnem
        dst, srcv_op = ins.ops[0], ins.ops[1]
        srcv = XMM_BASE + srcv_op[1]
        if m == "pextrb":
            lane, size = ins.ops[2][1] & 15, 1
        elif m == "pextrw":
            lane, size = ins.ops[2][1] & 7, 2
        elif m == "pextrd" and self._op_size(dst) == 8:
            lane, size = ins.ops[2][1] & 1, 8       # REX.W form: pextrq
        elif m in ("pextrd", "extractps"):
            lane, size = ins.ops[2][1] & 3, 4
        else:
            lane, size = ins.ops[2][1] & 1, 8
        if size == 8:
            a.neon_umov(T0, srcv, 8, lane, x=True)
        else:
            a.neon_umov(T0, srcv, size, lane)
        if dst[0] == "r":
            g = GMAP[dst[1]]
            a.mov(g, T0, sf=1 if self._op_size(dst) == 8 else 0)
        else:
            self._store(ins, dst, T0)

    def _emit_insert(self, ins):
        a = self.asm
        m = ins.mnem
        dstv = XMM_BASE + ins.ops[0][1]
        src, imm = ins.ops[1], ins.ops[2][1]
        if m == "pinsrb":
            size, lane = 1, imm & 15
        elif m == "pinsrw":
            size, lane = 2, imm & 7
        elif m == "pinsrd" and self._op_size(src) == 8:
            size, lane = 8, imm & 1                 # REX.W form: pinsrq
        elif m == "pinsrd":
            size, lane = 4, imm & 3
        else:
            size, lane = 8, imm & 1
        self._load(ins, src, T0)
        a.neon_ins_gpr(dstv, T0, size, lane)

    def _emit_insertps(self, ins, dstv):
        # imm8[7:6] = source lane, imm8[5:4] = destination lane, imm8[3:0] = zero mask;
        # zeroed lanes win over the inserted lane.
        a = self.asm
        src, imm = ins.ops[1], ins.ops[2][1]
        src_lane = (imm >> 6) & 3
        dst_lane = (imm >> 4) & 3
        zmask = imm & 0xF
        a.neon_mov(VTMP2, dstv)
        if src[0] == "v":
            a.neon_umov(T0, XMM_BASE + src[1], 4, src_lane)
        else:
            self._load(ins, src, T0)
        a.neon_ins_gpr(VTMP2, T0, 4, dst_lane)
        if zmask:
            keep = bytearray()
            for lane in range(4):
                keep += b"\x00" * 4 if (zmask >> lane) & 1 else b"\xff" * 4
            self._vconst(VTMP3, bytes(keep))
            a.neon_and(VTMP2, VTMP2, VTMP3)
        a.neon_mov(dstv, VTMP2)

    def _emit_movmsk(self, ins, dst_gpr):
        a = self.asm
        m = ins.mnem
        srcv = XMM_BASE + ins.ops[1][1]
        if m == "movmskps":
            a.neon_sshr(VTMP, srcv, 31, "4s")
            self._vconst(VTMP2, struct.pack("<4I", 1, 2, 4, 8))
            a.neon_and(VTMP, VTMP, VTMP2)
            a.neon_addv(VTMP3, VTMP, "4s")
            a.neon_umov(T0, VTMP3, 4, 0)
        elif m == "movmskpd":
            a.neon_sshr(VTMP, srcv, 63, "2d")
            self._vconst(VTMP2, struct.pack("<4I", 1, 0, 2, 0))
            a.neon_and(VTMP, VTMP, VTMP2)
            a.neon_addv(VTMP3, VTMP, "4s")
            a.neon_umov(T0, VTMP3, 4, 0)
        else:  # pmovmskb
            a.neon_sshr(VTMP, srcv, 7, "16b")
            self._vconst(VTMP2, bytes([1, 2, 4, 8, 16, 32, 64, 128] * 2))
            a.neon_and(VTMP, VTMP, VTMP2)
            a.neon_addv(VTMP3, VTMP, "16b", q=False)
            a.ext(VTMP4, VTMP, VTMP, 8)
            a.neon_addv(VTMP5, VTMP4, "16b", q=False)
            a.neon_umov(T0, VTMP3, 1, 0)
            a.neon_umov(T1, VTMP5, 1, 0)
            a.orr_r(T0, T0, T1, sf=0, shift=0, imm6=8)
        a.mov(dst_gpr, T0, sf=0)

    def _emit_pack(self, ins, dstv, src):
        a = self.asm
        method, ssize = {"packsswb": ("neon_sqxtn", 0), "packssdw": ("neon_sqxtn", 1),
                          "packuswb": ("neon_sqxtun", 0), "packusdw": ("neon_sqxtun", 1)}[ins.mnem]
        srcv = self._sse_src(ins, src, 16)
        a.neon_mov(VTMP, srcv)
        a.neon_mov(VTMP2, dstv)
        getattr(a, method)(dstv, VTMP2, ssize, False)
        getattr(a, method)(dstv, VTMP, ssize, True)

    def _emit_pmulhw(self, ins, dstv, src, signed):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        mul = a.neon_smull if signed else a.neon_umull
        mul(VTMP2, dstv, srcv, "4h", False)
        mul(VTMP3, dstv, srcv, "4h", True)
        a.neon_shrn(dstv, VTMP2, "4h", 16, False)
        a.neon_shrn(dstv, VTMP3, "4h", 16, True)

    def _emit_pmuludq(self, ins, dstv, src, signed):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_uzp1(VTMP2, dstv, dstv, "4s")
        a.neon_uzp1(VTMP3, srcv, srcv, "4s")
        (a.neon_smull if signed else a.neon_umull)(VTMP2, VTMP2, VTMP3, "2s", False)
        a.neon_mov(dstv, VTMP2)

    def _emit_pmaddwd(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_smull(VTMP2, dstv, srcv, "4h", False)
        a.neon_smull(VTMP3, dstv, srcv, "4h", True)
        a.neon_addp(dstv, VTMP2, VTMP3, "4s")

    def _emit_pmulhrsw(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_smull(VTMP2, dstv, srcv, "4h", False)
        a.neon_smull(VTMP3, dstv, srcv, "4h", True)
        self._vconst(VTMP4, struct.pack("<4I", 0x4000, 0x4000, 0x4000, 0x4000))
        a.neon_add(VTMP2, VTMP2, VTMP4, "4s")
        a.neon_add(VTMP3, VTMP3, VTMP4, "4s")
        a.neon_sshr(VTMP2, VTMP2, 15, "4s")
        a.neon_sshr(VTMP3, VTMP3, 15, "4s")
        a.neon_xtn(dstv, VTMP2, 1, False)
        a.neon_xtn(dstv, VTMP3, 1, True)

    def _emit_pmaddubsw(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_sshll(VTMP2, dstv, "8h", 0, False, True)    # unsigned dst bytes
        a.neon_sshll(VTMP3, srcv, "8h", 0, False, False)   # signed src bytes
        a.neon_mul(VTMP2, VTMP2, VTMP3, "8h")
        a.neon_sshll(VTMP4, dstv, "8h", 0, True, True)
        a.neon_sshll(VTMP5, srcv, "8h", 0, True, False)
        a.neon_mul(VTMP4, VTMP4, VTMP5, "8h")
        a.neon_uzp1(VTMP3, VTMP2, VTMP2, "8h")
        a.neon_uzp2(VTMP5, VTMP2, VTMP2, "8h")
        a.neon_sqadd(VTMP3, VTMP3, VTMP5, "8h")
        a.neon_uzp1(VTMP5, VTMP4, VTMP4, "8h")
        a.neon_uzp2(VTMP6, VTMP4, VTMP4, "8h")
        a.neon_sqadd(VTMP5, VTMP5, VTMP6, "8h")
        a.movi_zero(dstv)
        a.ins_elem(dstv, VTMP3, size=8, dst_lane=0)
        a.ins_elem(dstv, VTMP5, size=8, dst_lane=1)

    def _emit_psadbw(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_uabd(VTMP, dstv, srcv, "16b")
        a.neon_uaddlp(VTMP, VTMP, "16b")
        a.neon_uaddlp(VTMP, VTMP, "8h")
        a.neon_uaddlp(VTMP, VTMP, "4s")
        a.neon_mov(dstv, VTMP)

    def _emit_dp(self, ins, dstv, src, dbl):
        """dpps/dppd: imm8[7:4] masks the products, imm8[3:0] the result lanes.

        A cleared product bit contributes +0.0 instead of a product (the operands are
        masked off before the multiply, so NaN/Inf in a disabled lane cannot leak).
        The enabled products are added in the x86 order ((p0+p1)+(p2+p3) for dpps,
        p0+p1 for dppd). A cleared result-lane bit writes +0.0.
        """
        a = self.asm
        imm = ins.ops[2][1] & 0xFF
        unit = 8 if dbl else 4
        n = 16 // unit
        pmask = (imm >> 4) & ((1 << n) - 1)
        smask = imm & ((1 << n) - 1)
        if pmask == 0 or smask == 0:
            a.movi_zero(dstv)
            return
        srcv = self._sse_src(ins, src, 16)
        pbytes = bytearray()
        for lane in range(n):
            pbytes += b"\xff" * unit if (pmask >> lane) & 1 else b"\x00" * unit
        self._vconst(VTMP2, bytes(pbytes))
        a.neon_and(VTMP3, srcv, VTMP2)      # read src before VTMP is overwritten
        a.neon_and(VTMP, dstv, VTMP2)
        a.fmul_v(VTMP, VTMP, VTMP3, dbl)
        if not dbl:
            a.neon_rev64(VTMP2, VTMP, "4s", True)   # [p1, p0, p3, p2]
            a.fadd_v(VTMP, VTMP, VTMP2, False)       # [p0+p1, .., p2+p3, ..]
            a.ext(VTMP2, VTMP, VTMP, 8)              # [p2+p3, .., p0+p1, ..]
            a.fadd_v(VTMP, VTMP, VTMP2, False)       # (p0+p1)+(p2+p3) in every lane
        else:
            a.ext(VTMP2, VTMP, VTMP, 8)              # [p1, p0]
            a.fadd_v(VTMP, VTMP, VTMP2, True)        # p0+p1 in both lanes
        sbytes = bytearray()
        for lane in range(n):
            sbytes += b"\xff" * unit if (smask >> lane) & 1 else b"\x00" * unit
        self._vconst(VTMP2, bytes(sbytes))
        a.neon_and(dstv, VTMP, VTMP2)

    def _emit_mpsadbw(self, ins, dstv, src, imm):
        """66 0F 3A 42: eight sliding 4-byte SADs. imm8[1:0] is the source byte offset,
        imm8[2] the destination start (0 or 4 bytes); imm8[7:3] are ignored. Result word k
        is the SAD of src[off..off+3] against dst[start+k..start+k+3], k = 0..7."""
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        soff = imm & 3
        start = 4 if imm & 4 else 0
        a.ext(VTMP3, srcv, srcv, soff)              # low 4 bytes = src[soff..soff+3]
        a.neon_umov(T0, VTMP3, 4, 0)
        a.neon_dup_gpr(VTMP2, T0, 4)                # the four source bytes in every dword
        # result words 0..3 (destination windows k = 0..3)
        self._vconst(VTMP7, bytes(start + j // 4 + j % 4 for j in range(16)))
        a.tbl(VTMP4, dstv, VTMP7)                   # dword k = dst bytes start+k..start+k+3
        a.neon_uabd(VTMP5, VTMP4, VTMP2, "16b")
        a.neon_uaddlp(VTMP5, VTMP5, "16b")
        a.neon_uaddlp(VTMP5, VTMP5, "8h")           # four dword SADs
        a.neon_xtn(VTMP4, VTMP5, 1, False)          # words 0..3 in the low 64 bits
        # result words 4..7 (destination windows k = 4..7)
        self._vconst(VTMP7, bytes(start + 4 + j // 4 + j % 4 for j in range(16)))
        a.tbl(VTMP5, dstv, VTMP7)
        a.neon_uabd(VTMP6, VTMP5, VTMP2, "16b")
        a.neon_uaddlp(VTMP6, VTMP6, "16b")
        a.neon_uaddlp(VTMP6, VTMP6, "8h")
        a.neon_xtn(VTMP5, VTMP6, 1, False)          # words 4..7 in the low 64 bits
        a.ins_elem(dstv, VTMP4, size=8, dst_lane=0)
        a.ins_elem(dstv, VTMP5, size=8, dst_lane=1)

    def _emit_phminposuw(self, ins, dstv, src):
        """66 0F 38 41: min of the 8 unsigned words of src (only); dst = {index<<16 | min},
        bits 127:19 zero. A tie keeps the lowest index (like x86). No flag-setting
        instruction is used, so an arm-NZCV flag chain across this x86 insn stays intact."""
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_uminv(VTMP2, srcv, "8h")             # min of the 8 words in lane 0
        a.neon_dup_elem(VTMP2, VTMP2, 2, 0)         # broadcast the min to all 8 words
        a.neon_cmeq(VTMP3, srcv, VTMP2, "8h")       # 0xFFFF where a word equals the min
        self._vconst(VTMP4, struct.pack("<8H", 0, 1, 2, 3, 4, 5, 6, 7))
        self._vconst(VTMP5, b"\xff" * 16)
        a.neon_bsl(VTMP3, VTMP4, VTMP5)             # equal ? lane index : 0xFFFF
        a.neon_uminv(VTMP3, VTMP3, "8h")            # lowest equal index in lane 0
        a.neon_umov(T1, VTMP3, 2, 0)
        a.neon_umov(T0, VTMP2, 2, 0)
        a.lsl(T1, T1, 16, sf=0)
        a.orr_r(T1, T1, T0, sf=0)
        a.movi_zero(VTMP2)
        a.neon_ins_gpr(VTMP2, T1, 4, 0)
        a.neon_mov(dstv, VTMP2)

    def _emit_phaddsub(self, ins, dstv, src):
        a = self.asm
        m = ins.mnem
        srcv = self._sse_src(ins, src, 16)
        if m == "phaddw":
            a.neon_addp(dstv, dstv, srcv, "8h")
        elif m == "phaddd":
            a.neon_addp(dstv, dstv, srcv, "4s")
        else:
            shape = "4s" if m in ("phsubd",) else "8h"
            a.neon_uzp1(VTMP2, dstv, srcv, shape)
            a.neon_uzp2(VTMP3, dstv, srcv, shape)
            if m == "phsubw":
                a.neon_sub(dstv, VTMP2, VTMP3, shape)
            elif m == "phsubd":
                a.neon_sub(dstv, VTMP2, VTMP3, shape)
            elif m == "phaddsw":
                a.neon_sqadd(dstv, VTMP2, VTMP3, shape)
            else:
                a.neon_sqsub(dstv, VTMP2, VTMP3, shape)

    def _emit_psign(self, ins, dstv, src, shape):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.movi_zero(VTMP2)
        a.neon_cmgt(VTMP3, VTMP2, srcv, shape)      # 0 > src: src is negative
        a.neon_sub(VTMP4, VTMP2, dstv, shape)
        a.neon_bsl(VTMP3, VTMP4, dstv)              # mask ? -dst : dst
        a.neon_cmeq0(VTMP4, srcv, shape)
        a.neon_bsl(VTMP4, VTMP2, VTMP3)             # zero ? 0 : signed
        a.neon_mov(dstv, VTMP4)

    def _emit_pshufb(self, ins, dstv, src):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_mov(VTMP3, srcv)            # keep src when a memory load used VTMP
        a.movi_b(VTMP2, 0x0F)
        a.neon_and(VTMP, VTMP3, VTMP2)
        a.neon_ushr(VTMP2, VTMP3, 7, "16b")
        a.neon_shl(VTMP2, VTMP2, 4, "16b")
        a.neon_orr(VTMP, VTMP, VTMP2)
        a.tbl(VTMP4, dstv, VTMP)
        a.neon_mov(dstv, VTMP4)

    def _emit_palignr(self, ins, dstv, src, imm):
        a = self.asm
        imm &= 0xFF
        if imm >= 32:
            a.movi_zero(dstv)
            return
        if imm == 0:
            if src[0] == "v":
                a.neon_mov(dstv, XMM_BASE + src[1])
            else:
                self._mem_addr(src[1], ADDR_T)
                a.ldr_v(dstv, ADDR_T, 0, size=16)
            return
        srcv = self._sse_src(ins, src, 16)
        if imm >= 16:
            a.movi_zero(VTMP2)
            a.ext(dstv, dstv, VTMP2, imm - 16)
        else:
            a.ext(dstv, srcv, dstv, imm)

    def _emit_pmovx(self, ins, dstv, src, signed):
        a = self.asm
        m = ins.mnem
        suffix = m.replace("pmovsx", "").replace("pmovzx", "")
        srcv = self._sse_src(ins, src, {"bw": 8, "bd": 4, "bq": 2, "wd": 8, "wq": 4, "dq": 8}[suffix])
        chain = {"bw": ["8h"], "bd": ["8h", "4s"], "bq": ["8h", "4s", "2d"],
                 "wd": ["4s"], "wq": ["4s", "2d"], "dq": ["2d"]}[suffix]
        cur = srcv
        for i, dshape in enumerate(chain):
            out = dstv if i == len(chain) - 1 else VTMP2
            a.neon_sshll(out, cur, dshape, 0, False, not signed)
            cur = out

    def _emit_blend_imm(self, ins, dstv, src, imm, unit):
        a = self.asm
        n = 16 // unit
        imm &= (1 << n) - 1
        if imm == 0:
            return
        srcv = self._sse_src(ins, src, 16)
        if imm == (1 << n) - 1:
            a.neon_mov(dstv, srcv)
            return
        mask = bytearray()
        for lane in range(n):
            mask += b"\xff" * unit if (imm >> lane) & 1 else b"\x00" * unit
        self._sse_blend_mask(dstv, dstv, srcv, bytes(mask))

    def _emit_blendv(self, ins, dstv, src, unit):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.neon_mov(VTMP2, XMM_BASE)                 # implicit xmm0 mask
        if unit == 1:
            a.neon_sshr(VTMP2, VTMP2, 7, "16b")
        elif unit == 4:
            a.neon_sshr(VTMP2, VTMP2, 31, "4s")
        else:
            a.neon_sshr(VTMP2, VTMP2, 63, "2d")
        a.neon_bsl(VTMP2, srcv, dstv)
        a.neon_mov(dstv, VTMP2)

    def _emit_pshuf_lh(self, ins, dstv, imm, high):
        a = self.asm
        srcv = self._sse_src(ins, ins.ops[1], 16)
        idx = bytearray()
        if high:
            idx += bytes(range(8))
            for w in range(4):
                base = 8 + 2 * ((imm >> (2 * w)) & 3)
                idx += bytes((base, base + 1))
        else:
            for w in range(4):
                base = 2 * ((imm >> (2 * w)) & 3)
                idx += bytes((base, base + 1))
            idx += bytes(range(8, 16))
        self._vconst(VTMP7, bytes(idx))
        a.tbl(VTMP4, srcv, VTMP7)
        a.neon_mov(dstv, VTMP4)

    def _emit_shufp(self, ins, dstv, src, imm, dbl):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        if not dbl:
            idxa, idxb = bytearray(), bytearray()
            for i in range(4):
                sel = (imm >> (2 * i)) & 3
                if i < 2:
                    idxa += bytes(4 * sel + k for k in range(4))
                    idxb += b"\x00" * 4
                else:
                    idxa += b"\x00" * 4
                    idxb += bytes(4 * sel + k for k in range(4))
        else:
            sel0, sel1 = imm & 1, (imm >> 1) & 1
            idxa = bytearray(bytes(8 * sel0 + k for k in range(8)) + b"\x00" * 8)
            idxb = bytearray(b"\x00" * 8 + bytes(8 * sel1 + k for k in range(8)))
        self._vconst(VTMP7, bytes(idxa))
        a.tbl(VTMP4, dstv, VTMP7)
        self._vconst(VTMP7, bytes(idxb))
        a.tbl(VTMP5, srcv, VTMP7)
        self._sse_blend_mask(VTMP4, VTMP4, VTMP5, b"\x00" * 8 + b"\xff" * 8)
        a.neon_mov(dstv, VTMP4)

    def _emit_sse_varshift(self, ins, dstv, src):
        a = self.asm
        kind, shape = SSE_SHIFT_INFO[ins.mnem]
        width = NEON_ESIZE[shape]
        if src[0] == "m":
            self._mem_addr(src[1], ADDR_T)
            a.ldr(T0, ADDR_T, 0, size=8)
        else:
            a.neon_umov(T0, XMM_BASE + src[1], 8, 0, x=True)
        a.li(T1, width)
        a.cmp_r(T0, T1)
        a.csel(T0, T1, T0, "hi")           # clamp count to the element width
        if kind != "shl":
            a.sub_r(T0, 31, T0, sf=0)      # NEON shifts right for negative counts
        a.neon_dup_gpr(VTMP, T0, {"8h": 2, "4s": 4, "2d": 8}[shape])
        if kind == "sshr":
            a.neon_sshl(dstv, dstv, VTMP, shape)   # arithmetic shift right by count
        else:
            a.neon_ushl(dstv, dstv, VTMP, shape)   # left by count, logical right by -count

    def _emit_haddsub(self, ins, dstv, src, dbl):
        a = self.asm
        sub = ins.mnem.startswith("hsub")
        srcv = self._sse_src(ins, src, 16)
        shape = "2d" if dbl else "4s"
        a.neon_uzp1(VTMP2, dstv, srcv, shape)
        a.neon_uzp2(VTMP3, dstv, srcv, shape)
        (a.fsub_v if sub else a.fadd_v)(VTMP2, VTMP2, VTMP3, dbl)
        if dbl:
            a.neon_mov(dstv, VTMP2)
        else:
            idx = bytearray()
            for lane in (0, 2, 1, 3):
                idx += bytes(4 * lane + k for k in range(4))
            self._vconst(VTMP7, bytes(idx))
            a.tbl(dstv, VTMP2, VTMP7)

    def _emit_addsub(self, ins, dstv, src, dbl):
        a = self.asm
        srcv = self._sse_src(ins, src, 16)
        a.fsub_v(VTMP2, dstv, srcv, dbl)
        a.fadd_v(dstv, dstv, srcv, dbl)
        mask = b"\xff" * 8 + b"\x00" * 8 if dbl else b"\xff" * 4 + b"\x00" * 4 + b"\xff" * 4 + b"\x00" * 4
        self._vconst(VTMP, mask)
        a.neon_bsl(VTMP, VTMP2, dstv)      # mask ? (dst - src) : (dst + src)
        a.neon_mov(dstv, VTMP)

    def _emit_simd(self, ins):
        a = self.asm
        m, ops = ins.mnem, ins.ops
        if m not in SIMD_LEGACY_MNEMONICS:
            raise UnhandledInsn(ins, f"simd {m}")
        if m in ("movups", "movupd", "movaps", "movapd", "movdqa", "movdqu",
                 "movss", "movsd", "movd", "movq"):
            self._emit_sse_move(ins)
            return
        if m in ("pextrb", "pextrw", "pextrd", "pextrq", "extractps"):
            self._emit_extract(ins)
            return
        if m in ("pinsrb", "pinsrw", "pinsrd", "pinsrq"):
            self._emit_insert(ins)
            return
        if m in ("movmskps", "movmskpd", "pmovmskb"):
            self._emit_movmsk(ins, GMAP[ops[0][1]])
            return
        if m in ("cvttss2si", "cvttsd2si", "cvtss2si", "cvtsd2si"):
            self._emit_f2i_scalar(ins, GMAP[ops[0][1]], 1 if self._op_size(ops[0]) == 8 else 0)
            return
        if m in ("movntps", "movntpd", "movntdq"):
            if ops[0][0] != "m":
                raise UnhandledInsn(ins, f"{m} to register")
            self._mem_addr(ops[0][1], ADDR_T)
            a.str_v(XMM_BASE + ops[1][1], ADDR_T, 0, size=16)
            return
        if m in ("movlps", "movlpd", "movhps", "movhpd"):
            self._emit_half_move(ins)
            return
        dst = ops[0]
        if dst[0] != "v":
            raise UnhandledInsn(ins, f"simd {m} dst {dst}")
        dstv = XMM_BASE + dst[1]
        src = ops[1]
        if m == "movhlps":
            a.ins_elem(dstv, XMM_BASE + src[1], size=8, dst_lane=0, src_lane=1)
            return
        if m == "movlhps":
            a.ins_elem(dstv, XMM_BASE + src[1], size=8, dst_lane=1, src_lane=0)
            return
        if m == "movddup":
            if src[0] == "v":
                a.neon_dup_elem(dstv, XMM_BASE + src[1], 8, 0)
            else:
                self._mem_addr(src[1], ADDR_T)
                a.ldr_v(VTMP, ADDR_T, 0, size=8)
                a.neon_dup_elem(dstv, VTMP, 8, 0)
            return
        if m in ("movsldup", "movshdup"):
            srcv = self._sse_src(ins, src, 16)
            (a.neon_trn1 if m == "movsldup" else a.neon_trn2)(dstv, srcv, srcv, "4s")
            return
        if m == "movntdqa":
            if src[0] != "m":
                raise UnhandledInsn(ins, "movntdqa register source")
            self._mem_addr(src[1], ADDR_T)
            a.ldr_v(dstv, ADDR_T, 0, size=16)
            return
        if m == "lddqu":
            srcv = self._sse_src(ins, src, 16)
            a.neon_mov(dstv, srcv)
            return
        if m in SSE_LOGIC:
            srcv = self._sse_src(ins, src, 16)
            kind = SSE_LOGIC[m]
            if kind == "and":
                a.neon_and(dstv, dstv, srcv)
            elif kind == "andn":
                a.neon_bic(dstv, srcv, dstv)    # (~dst) & src
            elif kind == "or":
                a.neon_orr(dstv, dstv, srcv)
            else:
                a.neon_eor(dstv, dstv, srcv)
            return
        if m in ("pabsb", "pabsw", "pabsd"):
            srcv = self._sse_src(ins, src, 16)
            a.neon_abs(dstv, srcv, {"pabsb": "16b", "pabsw": "8h", "pabsd": "4s"}[m])
            return
        if m in SSE_PACKED:
            method, shape = SSE_PACKED[m]
            srcv = self._sse_src(ins, src, 16)
            getattr(a, method)(dstv, dstv, srcv, shape)
            return
        if m in SSE_SHIFT_INFO:
            if ops[1][0] == "i":
                self._emit_sse_shift(ins, dstv, ops)
            else:
                self._emit_sse_varshift(ins, dstv, src)
            return
        if m in ("psrldq", "pslldq"):
            self._emit_sse_shift(ins, dstv, ops)
            return
        if m == "pshufd":
            self._emit_pshufd(ins, dstv, src, ops[2][1] & 0xFF)
            return
        if m in ("pshuflw", "pshufhw"):
            self._emit_pshuf_lh(ins, dstv, ops[2][1] & 0xFF, m == "pshufhw")
            return
        if m == "pshufb":
            self._emit_pshufb(ins, dstv, src)
            return
        if m == "palignr":
            self._emit_palignr(ins, dstv, src, ops[2][1])
            return
        if m in ("shufps", "shufpd"):
            self._emit_shufp(ins, dstv, src, ops[2][1] & 0xFF, m == "shufpd")
            return
        if m in ("blendps", "blendpd", "pblendw"):
            self._emit_blend_imm(ins, dstv, src, ops[2][1], {"blendps": 4, "blendpd": 8, "pblendw": 2}[m])
            return
        if m in ("blendvps", "blendvpd", "pblendvb"):
            self._emit_blendv(ins, dstv, src, {"blendvps": 4, "blendvpd": 8, "pblendvb": 1}[m])
            return
        if m == "insertps":
            self._emit_insertps(ins, dstv)
            return
        if m == "ptest":
            self._emit_ptest(ins, dstv, src)
            return
        if m in ("comiss", "ucomiss", "comisd", "ucomisd"):
            self._emit_simd_cc(ins, dstv, src)
            return
        if m in ("cmpps", "cmppd", "cmpss", "cmpsd"):
            self._emit_fp_cmp(ins, dstv, src)
            return
        if m in ("minps", "minpd", "minss", "minsd", "maxps", "maxpd", "maxss", "maxsd"):
            self._emit_fp_minmax(ins, dstv, src)
            return
        if m[:2] in ("cv",) and "2" in m:
            self._emit_cvt(ins, dstv)
            return
        if m.startswith("round"):
            self._emit_round(ins, dstv, src, ops[2][1], m[-2:] in ("ps", "pd"), m[-1] == "d")
            return
        if m in ("addsubps", "addsubpd"):
            self._emit_addsub(ins, dstv, src, m == "addsubpd")
            return
        if m in ("haddps", "haddpd", "hsubps", "hsubpd"):
            self._emit_haddsub(ins, dstv, src, m.endswith("pd"))
            return
        if m in SSE_UNPACK:
            method, shape = SSE_UNPACK[m]
            srcv = self._sse_src(ins, src, 16)
            getattr(a, method)(dstv, dstv, srcv, shape)
            return
        if m in ("packsswb", "packssdw", "packuswb", "packusdw"):
            self._emit_pack(ins, dstv, src)
            return
        if m in ("pmulhw", "pmulhuw"):
            self._emit_pmulhw(ins, dstv, src, m == "pmulhw")
            return
        if m in ("pmuludq", "pmuldq"):
            self._emit_pmuludq(ins, dstv, src, m == "pmuldq")
            return
        if m == "pmaddwd":
            self._emit_pmaddwd(ins, dstv, src)
            return
        if m == "pmulhrsw":
            self._emit_pmulhrsw(ins, dstv, src)
            return
        if m == "pmaddubsw":
            self._emit_pmaddubsw(ins, dstv, src)
            return
        if m == "psadbw":
            self._emit_psadbw(ins, dstv, src)
            return
        if m in ("dpps", "dppd"):
            self._emit_dp(ins, dstv, src, m == "dppd")
            return
        if m == "mpsadbw":
            self._emit_mpsadbw(ins, dstv, src, ops[2][1] & 0xFF)
            return
        if m == "phminposuw":
            self._emit_phminposuw(ins, dstv, src)
            return
        if m in ("phaddw", "phaddd", "phaddsw", "phsubw", "phsubd", "phsubsw"):
            self._emit_phaddsub(ins, dstv, src)
            return
        if m in ("psignb", "psignw", "psignd"):
            self._emit_psign(ins, dstv, src, {"psignb": "16b", "psignw": "8h", "psignd": "4s"}[m])
            return
        if m.startswith("pmovsx") or m.startswith("pmovzx"):
            self._emit_pmovx(ins, dstv, src, m.startswith("pmovsx"))
            return
        if m[:-2] in SSE_FP_STEMS:
            self._emit_sse_float(ins, dstv, src)
            return
        raise UnhandledInsn(ins, f"simd {m}")

    def _emit_popcnt(self, ins):
        a = self.asm
        dst, src = ins.ops
        if dst[0] != "r":
            raise UnhandledInsn(ins, "popcnt to memory")
        self._load(ins, src, T0)
        a.fmov_d_from_x(VTMP, T0)
        a.neon_cnt(VTMP, VTMP)
        a.neon_addv(VTMP2, VTMP, "16b")
        a.neon_umov(T0, VTMP2, 1, 0)
        a.stur(31, CTX_REG, CTX_A, size=8)     # AF = 0 for rt_mkflags pushf/lahf path
        a.stur(31, CTX_REG, CTX_B, size=8)
        # POPCNT sets ZF from the result and clears CF, PF, AF, OF, SF.
        a.tst_r(T0, T0, sf=0)              # arm Z = (T0 == 0), C = V = N = 0
        a.cset(T1, "eq", sf=0)
        a.lsl(T1, T1, 6, sf=0)
        a.stur(T1, CTX_REG, CTX_EFLAGS, size=4)
        a.li(T1, 1)                        # odd parity: PF = 0 for ctx.res readers
        a.stur(T1, CTX_REG, CTX_RES, size=8)
        a.mov(GMAP[dst[1]], T0, sf=1 if self._op_size(dst) == 8 else 0)

    def _emit_one(self, ins):
        k, m = ins.kind, ins.mnem
        if k == "simd":
            self._emit_simd(ins)
        elif m == "popcnt" and k == "alu":
            self._emit_popcnt(ins)
        elif k == "mov":
            self._emit_mov(ins)
        elif k == "lea":
            self._emit_lea(ins)
        elif k == "alu":
            self._emit_alu(ins)
        elif k in ("push", "pop"):
            self._emit_pushpop(ins)
        elif k == "xchg":
            self._emit_xchg(ins)
        elif k == "conv":
            self._emit_conv(ins)
        elif k == "shift":
            self._emit_shift(ins)
        elif k == "mul":
            self._emit_mul(ins)
        elif k == "str":
            self._emit_str(ins)
        elif k == "cc":
            self._emit_setcc(ins) if m == "setcc" else self._emit_cmov(ins)
        elif k == "branch":
            self._emit_branch(ins)
        elif k == "call":
            self._emit_call(ins)
        elif k == "ret":
            self._emit_ret(ins)
        elif k == "leave":
            self._emit_leave(ins)
        elif m == "bswap":
            sz = self._op_size(ins.ops[0])
            g = GMAP[ins.ops[0][1]]
            self.asm.rev(g, g, 1 if sz == 8 else 0)
        elif m == "cld":
            pass
        elif m == "std":
            raise UnhandledInsn(ins, "std/DF=1")
        elif k == "nop":
            pass
        else:
            raise UnhandledInsn(ins, f"kind {k}")

    def _producer_ok(self, ins):
        """True when the reaching arm-NZCV producer actually writes every flag the cc reads."""
        prod = self.arm_path.get(ins.addr)
        if prod is None or prod.mnem not in FLAG_WRITERS:
            return False
        return set(CC_FLAGS[ins.cc]) <= set(FLAG_WRITERS[prod.mnem])

    def _emit_setcc(self, ins):
        a = self.asm
        op = ins.ops[0]
        tl, dl = self._skip_lbl(), self._skip_lbl()
        if ins.cc not in ("p", "np") and self._producer_ok(ins):
            cond = self._arm_cond(ins.cc, self.arm_path[ins.addr].mnem)
            if isinstance(cond, str) and cond != "al":
                # CSET writes 0/1 directly from arm NZCV; no branch needed
                if op[0] == "r" and op[2] >= 4:
                    a.cset(GMAP[op[1]], cond, sf=0)
                else:
                    a.cset(T0, cond, sf=0)
                    self._store(ins, op, T0)
                return
            if cond == "al" or cond is None:
                if op[0] == "r" and op[2] >= 4:
                    g = GMAP[op[1]]
                    a.movz(g, 1 if cond == "al" else 0, 0, sf=0)
                    return
                a.movz(T0, 1 if cond == "al" else 0, 0, sf=0)
                self._store(ins, op, T0)
                return
        if ins.cc in ("p", "np"):
            self._parity_jcc(ins, tl)
        elif self._producer_ok(ins):
            self._cond_branch(cond, tl)
        else:
            self._ctx_jcc(ins.cc, tl)
        a.movz(T0, 0, 0, sf=0)
        a.b(dl)
        a.label(tl)
        a.movz(T0, 1, 0, sf=0)
        a.label(dl)
        self._store(ins, op, T0)

    def _emit_cmov(self, ins):
        a = self.asm
        dst, src = ins.ops
        if dst[0] != "r":
            raise UnhandledInsn(ins, "cmov to memory")
        g = GMAP[dst[1]]
        sz = self._op_size(dst)
        sf = 1 if sz == 8 else 0
        if ins.cc not in ("p", "np") and self._producer_ok(ins):
            cond = self._arm_cond(ins.cc, self.arm_path[ins.addr].mnem)
            if cond == "al":
                if src[0] == "r" and src[2] == sz and sz >= 4:
                    a.mov(g, GMAP[src[1]], sf)
                else:
                    self._load(ins, src, T0)
                    a.mov(g, T0, sf)
                return
            if cond is None:
                return
            if isinstance(cond, str):
                # CSEL keeps the destination in place: csel g, source, g, cond
                if sz >= 4:
                    if src[0] == "r" and src[2] == sz:
                        a.csel(g, GMAP[src[1]], g, cond, sf)
                    else:
                        self._load(ins, src, T0)
                        a.csel(g, T0, g, cond, sf)
                    return
                self._load(ins, src, T0)
                self._load(ins, dst, T1, as_size=sz)
                a.csel(g, T0, T1, cond, sf)
                return
        self._load(ins, src, T3)        # T0/T1 are used by the condition tests
        tl = self._skip_lbl()
        done = self._skip_lbl()
        if ins.cc in ("p", "np"):
            self._parity_jcc(ins, tl)
        elif self._producer_ok(ins):
            self._cond_branch(cond, tl)
        else:
            self._ctx_jcc(ins.cc, tl)
        a.b(done)
        a.label(tl)
        a.mov(g, T3, sf)
        a.label(done)

    def translate(self):
        for ins in self.insns:
            if ins.addr in self.leaders:
                self.asm.label(self._lbl(ins.addr))
            try:
                self._emit_one(ins)
                self.stats["insns"] += 1
            except UnhandledInsn as e:
                self.stats["unhandled"].append(f"{ins.mnem}@{ins.addr:x}:{e.why}")
                self.asm.brk(0x100)
            except Exception as e:
                self.stats["unhandled"].append(f"{ins.mnem}@{ins.addr:x}:{e}")
                self.asm.brk(0x100)
        # external-target stubs
        for gva, lbl in self.exit_stubs.items():
            self.asm.label(lbl)
            self.asm.li(ADDR_T, gva)
            self.asm.b("rt_dispatch")
        return self.insns[0].addr


# ---------------------------------------------------------------------------
# runtime + ELF
# ---------------------------------------------------------------------------

def emit_rt(a: Asm, table_va, bare_metal=False, ctx_va=None):
    """rt_dispatch + rt_mkflags. table_va is the host VA of the pc table.

    Exit protocol: guest pc 0 means "leave the translated world".
      bare_metal=False -> linux svc exit(edi)
      bare_metal=True  -> semihosting: print "R=xxxxxxxx" (guest edi) then SYS_EXIT
    """
    a.label("rt_dispatch")
    a.cbnz(ADDR_T, "rt_lookup")
    a.mov(0, GMAP[7], sf=0)          # result = guest edi
    if bare_metal:
        a.bl("rt_print")
        a.movz(0, 0x18, 0, sf=0)     # SYS_EXIT
        a.li(1, ctx_va + 0x38, pad4=True)  # -> {0x20026, status} block
        a.emit(0xD45E0000)           # hlt #0xF000
    else:
        a.movz(8, 93, 0)
        a.svc(0)
    a.label("rt_lookup")
    a.li(LINK, table_va, pad4=True)
    a.label("rt_scan")
    a.ldr_post(0, LINK, 16)
    a.cbz(0, "rt_miss")
    a.cmp_r(0, ADDR_T)
    a.bcond("ne", "rt_scan")
    a.ldur(0, LINK, -8, size=8)
    a.br(0)
    a.label("rt_miss")
    a.brk(1)
    # rt_mkflags: x0=kind (0 add,1 sub,2 logic), x1=x86 eflags bit mask; NZCV + ctx -> ctx.eflags.
    # clobbers x0-x4,x6,x7,x30; PRESERVES NZCV (saved in x5).
    a.label("rt_mkflags")
    a.mrs_nzcv(5)
    a.mrs_nzcv(2)
    a.ubfx(6, 2, 31, 1)          # SF
    a.lsl(6, 6, 7)
    a.ubfx(3, 2, 30, 1)          # ZF
    a.lsl(3, 3, 6)
    a.orr_r(6, 6, 3)
    a.ubfx(3, 2, 28, 1)          # OF
    a.lsl(3, 3, 11)
    a.orr_r(6, 6, 3)
    a.ubfx(3, 2, 29, 1)          # arm C
    a.eor_i(4, 3, 1, sf=0)
    a.cmp(0, 1, sf=0)
    a.csel(3, 4, 3, "eq", sf=0)  # kind==sub -> invert to x86 borrow
    a.cmp(0, 2, sf=0)
    a.csel(3, 31, 3, "eq", sf=0) # kind==logic -> CF=0
    a.orr_r(6, 6, 3)
    a.ldur(3, CTX_REG, CTX_RES, size=8)
    a.eor_shift(3, 3, 3, 1, 4, sf=0)
    a.eor_shift(3, 3, 3, 1, 2, sf=0)
    a.eor_shift(3, 3, 3, 1, 1, sf=0)
    a.and_i(3, 3, 1, sf=0)
    a.eor_i(3, 3, 1, sf=0)       # PF
    a.lsl(3, 3, 2)
    a.orr_r(6, 6, 3)
    a.ldur(3, CTX_REG, CTX_A, size=8)
    a.ldur(4, CTX_REG, CTX_B, size=8)
    a.eor_r(3, 3, 4)
    a.ldur(4, CTX_REG, CTX_RES, size=8)
    a.eor_r(3, 3, 4)
    a.and_i(3, 3, 0x10, sf=0)    # AF
    a.cmp(0, 2, sf=0)
    a.csel(3, 31, 3, "eq", sf=0) # kind==logic -> AF=0
    a.orr_r(6, 6, 3)
    # merge: ctx.eflags = (old & ~mask) | (new & mask); x1 = x86 bit mask
    a.ldr(7, CTX_REG, CTX_EFLAGS, size=4)
    a.bic_r(7, 7, 1, sf=0)
    a.and_r(6, 6, 1, sf=0)
    a.orr_r(7, 7, 6, sf=0)
    a.str(7, CTX_REG, CTX_EFLAGS, size=4)
    a.msr_nzcv(5)
    a.ret(LINK)
    if bare_metal:
        # rt_print: w0 -> "R=xxxxxxxx\n\0" at ctx+0x40, SYS_WRITE0 it. clobbers x0-x5.
        a.label("rt_print")
        a.movz(1, 0x3D52, 0, sf=0)            # "R="
        a.str(1, CTX_REG, 0x40, size=2)
        a.str(31, CTX_REG, 0x48, size=8)      # zero digit tail + terminator
        a.movz(4, 28, 0, sf=0)
        a.movz(5, 0, 0, sf=0)
        a.label("rt_phex")
        a.lsrv(3, 0, 4, sf=0)
        a.and_i(3, 3, 0xF, sf=0)
        a.cmp(3, 10, sf=0)
        a.movz(2, ord("0"), 0, sf=0)
        a.movz(1, ord("a") - 10, 0, sf=0)
        a.csel(2, 2, 1, "cc", sf=0)
        a.add_r(3, 3, 2, sf=0)
        # buffer offset 2 + digit index (5)
        a.add_r(1, 5, CTX_REG, sf=1)
        a.str(3, 1, 0x42, size=1)
        a.add(5, 5, 1, sf=0)
        a.subs(4, 4, 4, sf=0)
        a.bcond("ge", "rt_phex")
        a.movz(1, 0x0A, 0, sf=0)
        a.add_r(2, 5, CTX_REG, sf=1)
        a.str(1, 2, 0x42, size=1)
        a.movz(0, 4, 0, sf=0)                 # SYS_WRITE0
        a.add(1, CTX_REG, 0x40)
        a.emit(0xD45E0000)                    # hlt #0xF000
        a.ret(LINK)


def translate_function(code, guest_va):
    """Decode and translate one function's x86-64 bytes. Returns FunctionTranslator."""
    good = []
    for i in disasm(code, guest_va):
        if i.unknown or i.error:
            break
        good.append(i)
    tr = FunctionTranslator(good)
    tr.translate()
    return tr


def _finalize_full(a, rx_base, off):
    """Resolve fixups. Labels are raw word positions; the host VA of a label is
    `rx_base + off + pos` (off = stub/lead-in bytes prepended by the caller)."""
    for idx, kind, lbl in a.fixups:
        if kind in ("tbl_guest", "tbl_host"):
            continue
        tgt = a.labels[lbl]
        here = idx * 4
        if kind == "b26":
            a.words[idx] |= ((tgt - here) >> 2) & 0x03FFFFFF
        elif kind in ("cond19", "cb19"):
            a.words[idx] |= (((tgt - here) >> 2) & 0x7FFFF) << 5
        elif kind == "tb14":
            a.words[idx] |= (((tgt - here) >> 2) & 0x3FFF) << 5
    for idx, kind, lbl in a.fixups:
        if kind == "tbl_guest":
            a.words[idx] = lbl & 0xFFFFFFFF
            a.words[idx + 1] = (lbl >> 32) & 0xFFFFFFFF
        elif kind == "tbl_host":
            va = rx_base + off + a.labels[lbl]
            a.words[idx] = va & 0xFFFFFFFF
            a.words[idx + 1] = (va >> 32) & 0xFFFFFFFF
    return b"".join(struct.pack("<I", w) for w in a.words)


def build_test_elf(code, guest_va, rw_base=0x700000, rx_base=0x400000):
    """Full pipeline: x86-64 function bytes -> runnable aarch64 ELF bytes + translator stats.

    Layout: [stub @ RX_BASE][image @ RX_BASE+0x1000][rt][pc table]
    The stub sets up ctx + guest stack and jumps to the translated entry.
    """
    stub = Asm()
    stub.li(CTX_REG, rw_base)
    stub.li(GMAP[4], rw_base + 0x8000)
    stub.li(GTMP, rx_base + 0x1000)   # entry offset patched after assembly
    stub.br(GTMP)
    stub_b = stub.finalize()
    assert len(stub_b) <= 0x1000

    tr = translate_function(code, guest_va)
    # emit rt once to learn its length so the pc-table VA is known up front
    # (the table-VA li is pad4, so rt length is value-independent)
    probe = Asm()
    emit_rt(probe, 0)
    rt_len = probe.tell()

    a = Asm()
    a.words += tr.asm.words
    for name, pos in tr.asm.labels.items():
        a.labels[name] = pos
    for f in tr.asm.fixups:
        a.fixups.append(f)
    end = 0x1000 + a.tell() + rt_len
    rt_va = rx_base + ((end + 15) & ~15)
    emit_rt(a, rt_va)
    while 0x1000 + a.tell() < rt_va - rx_base:
        a.emit(0)
    tbl_va = rx_base + 0x1000 + a.tell()
    assert a.tell() == tr.asm.tell() + rt_len + (tbl_va - rt_va)
    a.label("pc_table")
    for gva in sorted(tr.leaders):
        a.words += [0, 0, 0, 0]
        a.fixups += [(len(a.words) - 4, "tbl_guest", gva),
                      (len(a.words) - 2, "tbl_host", f"G{gva:x}")]
    a.words += [0, 0, 0, 0]
    img = _finalize_full(a, rx_base, 0x1000)
    assert a.labels["pc_table"] == tbl_va - rx_base - 0x1000

    entry_va = rx_base + 0x1000 + a.labels[f"G{tr.insns[0].addr:x}"]
    # entry stub: sits right after the ELF headers (va = rx_base + its file offset)
    stub = Asm()
    stub.li(CTX_REG, rw_base)
    stub.li(GMAP[4], rw_base + 0x8000)
    stub.li(GTMP, entry_va)
    stub.br(GTMP)
    stub_b = stub.finalize()

    rw = bytearray(max(0x10000, guest_va - rw_base + len(code) + 0x1000))
    rw[guest_va - rw_base:guest_va - rw_base + len(code)] = code

    hdr_len = 64 + 56 * 2
    stub_va = rx_base + hdr_len
    rx_file_sz = 0x1000 + len(img)
    rw_file_off = (rx_file_sz + 0xFFF) & ~0xFFF
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    ehdr = ident + struct.pack("<HHIQQQIHHHHHH", 2, 0xB7, 1, stub_va, 64, 0, 0,
                               64, 56, 2, 0, 0, 0)
    ph_rx = struct.pack("<IIQQQQQQ", 1, 5, 0, rx_base, rx_base,
                        rx_file_sz, rx_file_sz, 0x1000)
    ph_rw = struct.pack("<IIQQQQQQ", 1, 6, rw_file_off, rw_base, rw_base,
                        len(rw), len(rw), 0x1000)
    out = bytearray()
    out += ehdr + ph_rx + ph_rw
    out += stub_b
    out += bytes(0x1000 - len(out))
    out += img
    out += bytes(rw_file_off - len(out))
    out += rw
    return bytes(out), tr


KERNEL_BASE = 0x40080000          # qemu-system virt -kernel load address
KERNEL_RW = 0x47000000            # scratch RAM: ctx @ +0, guest stack @ +0x8000


def build_test_kernel(code, guest_va, rw_base=KERNEL_RW, rx_base=KERNEL_BASE):
    """x86-64 function bytes -> flat aarch64 kernel image for qemu-system-aarch64.

    Layout: [boot stub][translated code][rt][pc table], all inside the image at
    rx_base. Guest code bytes are NOT mapped (no RIP-relative/self reads in
    tests). Guest ret off an empty stack hits pc 0 -> semihosting exit.
    Returns (image_bytes, translator).
    """
    tr = translate_function(code, guest_va)
    probe = Asm()
    emit_rt(probe, 0, bare_metal=True, ctx_va=0)
    rt_len = probe.tell()

    def stub_bytes(entry_va):
        s = Asm()
        # QEMU starts the kernel with FP/SIMD trapped (CPACR_EL1.FPEN = 0) and with strict
        # alignment (SCTLR_EL1.A = 1): enable the FP/SIMD unit and allow the unaligned
        # loads/stores the translator emits, as an OS does.
        s.li(GTMP, 0x300000)
        s.msr_cpacr_el1(GTMP)
        s.li(GTMP, 0)
        s.mrs_sctlr_el1(GTMP)
        s.movn(T0, 2)
        s.and_r(GTMP, GTMP, T0)
        s.msr_sctlr_el1(GTMP)
        s.isb()
        s.li(CTX_REG, rw_base)
        s.movz(0, 0x246, 0, sf=0)          # starting EFLAGS: ZF|PF|IF|bit1, as the native oracle starts
        s.str(0, CTX_REG, 0, size=4)
        s.li(GMAP[4], rw_base + 0x8000)
        s.str(31, GMAP[4], 0)              # guest stack top: sentinel ret -> pc 0
        s.li(0, 0x20026)
        s.str(0, CTX_REG, 0x38, size=4)    # ADP_Stopped_ApplicationExit
        s.li(GTMP, entry_va, pad4=True)
        s.br(GTMP)
        return s.finalize()

    stub_len = len(stub_bytes(rx_base))    # length fixed: entry li is pad4
    a = Asm()
    a.words += tr.asm.words
    for name, pos in tr.asm.labels.items():
        a.labels[name] = pos
    a.fixups += tr.asm.fixups
    # the dispatch table holds 64-bit guest/host pairs: align it to 16 bytes (SCTLR.A or not,
    # an 8-byte LDR from a 4-mod-8 address takes an alignment fault)
    end = stub_len + a.tell() + rt_len
    rt_va = rx_base + ((end + 15) & ~15)
    emit_rt(a, rt_va, bare_metal=True, ctx_va=rw_base)
    while stub_len + a.tell() < rt_va - rx_base:
        a.emit(0)
    tbl_va = rx_base + stub_len + a.tell()
    assert tbl_va == rt_va
    a.label("pc_table")
    for gva in sorted(tr.leaders):
        a.words += [0, 0, 0, 0]
        a.fixups += [(len(a.words) - 4, "tbl_guest", gva),
                      (len(a.words) - 2, "tbl_host", f"G{gva:x}")]
    a.words += [0, 0, 0, 0]
    img = _finalize_full(a, rx_base, stub_len)
    entry_va = rx_base + stub_len + a.labels[f"G{tr.insns[0].addr:x}"]
    return stub_bytes(entry_va) + img, tr


QEMU_BIN = os.environ.get(
    "QEMU_AARCH64",
    "/home/nolan/.nix-profile/bin/qemu-system-aarch64"
    if os.path.exists("/home/nolan/.nix-profile/bin/qemu-system-aarch64")
    else "qemu-system-aarch64")


_HLT_F000 = 0xD45E0000
_UC_RAM_BASE = 0x40000000          # qemu virt RAM window the kernel image is linked for
_UC_RAM_SIZE = 0x08000000
_UC_MAX_INSNS = 20_000_000


def find_qemu():
    """Absolute path of qemu-system-aarch64, or None when QEMU is not installed.

    Order: QEMU_AARCH64 (or the default binary name) when that path exists, PATH, beside a
    frozen vice-recomp.exe, then the default Windows install folder.
    """
    if os.path.exists(QEMU_BIN):
        return QEMU_BIN
    found = shutil.which(QEMU_BIN)
    if found:
        return found
    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)),
                                       "qemu-system-aarch64.exe" if os.name == "nt" else "qemu-system-aarch64"))
    if os.name == "nt":
        candidates.append(os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "qemu",
                                       "qemu-system-aarch64.exe"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def run_image_unicorn(img, timeout_us=15_000_000, max_insn=_UC_MAX_INSNS):
    """Run a flat kernel image (from build_test_kernel) on Unicorn's arm64 CPU.

    Needs the optional `unicorn` package; the rest of this file stays standard library only.
    Returns the semihosting output bytes (the "R=xxxxxxxx" line)."""
    try:
        from unicorn import Uc, UC_ARCH_ARM64, UC_MODE_ARM, UC_HOOK_CODE, UcError
        from unicorn.arm64_const import UC_ARM64_REG_PC, UC_ARM64_REG_X0, UC_ARM64_REG_X1
    except ImportError as e:
        if getattr(sys, "frozen", False):
            raise RuntimeError(
                "no arm64 runner: --run needs qemu-system-aarch64; install QEMU for Windows "
                "(https://www.qemu.org/download/) and put it on PATH, set QEMU_AARCH64 to its path, "
                "or copy it next to vice-recomp.exe") from e
        raise RuntimeError("no arm64 runner available: install qemu-system-aarch64, or the "
                           "unicorn module (pip install unicorn)") from e
    mu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    mu.mem_map(_UC_RAM_BASE, _UC_RAM_SIZE)
    mu.mem_write(KERNEL_BASE, img)
    out = bytearray()
    status = {"exit": None, "stopped": None, "error": None}

    def hlt_hook(uc, address, size, user):
        # semihosting hlt #0xF000: x0 = operation, x1 = argument
        op = uc.reg_read(UC_ARM64_REG_X0) & 0xFFFFFFFF
        arg = uc.reg_read(UC_ARM64_REG_X1)
        if op == 4:  # SYS_WRITE0
            buf = bytearray()
            while len(buf) < 4096:
                b = uc.mem_read(arg, 1)
                if b == b"\x00":
                    break
                buf += b
                arg += 1
            out.extend(buf)
            # Unicorn cannot resume from inside a code hook: remember the next pc and restart
            status["stopped"] = address + 4
            uc.emu_stop()
        elif op == 0x18:  # SYS_EXIT
            reason, code = struct.unpack("<II", uc.mem_read(arg, 8))
            status["exit"] = (reason, code)
            uc.emu_stop()
        else:
            status["error"] = f"unexpected semihosting op {op:#x} at {address:#x}"
            uc.emu_stop()

    for off in range(0, len(img) - 3, 4):
        if struct.unpack_from("<I", img, off)[0] == _HLT_F000:
            mu.hook_add(UC_HOOK_CODE, hlt_hook, begin=KERNEL_BASE + off, end=KERNEL_BASE + off)
    pc = KERNEL_BASE
    try:
        while True:
            mu.emu_start(pc, 0, timeout=timeout_us, count=max_insn)
            if status["exit"] is not None:
                break
            if status["error"]:
                raise RuntimeError(status["error"])
            if status["stopped"] is None:
                at = mu.reg_read(UC_ARM64_REG_PC)
                raise RuntimeError(f"kernel did not reach exit (pc={at:#x})")
            pc = status["stopped"]
            status["stopped"] = None
    except UcError as e:
        at = mu.reg_read(UC_ARM64_REG_PC)
        raise RuntimeError(f"unicorn error {e} at pc={at:#x}") from e
    return bytes(out)


def run_kernel(code, guest_va=0x46000000, timeout=15):
    """Build + run the translated function; returns (output_bytes, translator).

    Uses qemu-system-aarch64 semihosting when QEMU is installed, else the built-in Unicorn
    runner. Semihosting output carries the "R=xxxxxxxx" line (stderr with -serial stdio)."""
    img, tr = build_test_kernel(code, guest_va)
    qemu = find_qemu()
    if qemu:
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(img)
            path = f.name
        try:
            p = subprocess.run(
                [qemu, "-M", "virt", "-cpu", "cortex-a53", "-kernel", path,
                 "-semihosting", "-nographic", "-monitor", "none", "-serial", "stdio"],
                capture_output=True, timeout=timeout)
            return p.stderr + p.stdout, tr
        finally:
            os.unlink(path)
    try:
        return run_image_unicorn(img, timeout_us=int(timeout * 1_000_000)), tr
    except RuntimeError as e:
        un = tr.stats["unhandled"]
        if un:
            raise RuntimeError(f"{e} (unhandled: {un})") from e
        raise


def run_result(code, guest_va=0x46000000):
    """Run and parse 'R=xxxxxxxx' -> int (the guest edi at exit)."""
    out, tr = run_kernel(code, guest_va)
    for line in out.split():
        if line.startswith(b"R="):
            return int(line[2:], 16), tr
    raise RuntimeError(f"no result in output: {out!r} (unhandled: {tr.stats['unhandled']})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _read_file(path):
    with open(path, "rb") as f:
        return f.read()


def _cmd_disasm(args):
    data = _read_file(args.file)
    base = 0 if args.base is None else args.base
    for ins in disasm(data, base):
        raw = data[ins.addr - base:ins.addr - base + max(ins.size, 1)]
        print(f"{ins.addr:10x}  {raw.hex():24} {ins}")
        if ins.error or ins.unknown:
            break


def _cmd_emit_kernel(args):
    data = _read_file(args.kernel_file)
    base = 0x46000000 if args.base is None else args.base
    img, tr = build_test_kernel(data, base)
    with open(args.out, "wb") as f:
        f.write(img)
    print(f"wrote {args.out}: {len(img)} bytes, {tr.stats['insns']} translated, "
          f"{len(tr.stats['unhandled'])} unhandled")
    for u in tr.stats["unhandled"]:
        print(f"unhandled: {u}", file=sys.stderr)
    return 1 if tr.stats["unhandled"] else 0


def _cmd_run(args):
    data = _read_file(args.run_file)
    base = 0x46000000 if args.base is None else args.base
    try:
        result, tr = run_result(data, base)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"R={result:08x}  ({tr.stats['insns']} translated, "
          f"{len(tr.stats['unhandled'])} unhandled)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="x86-64 -> arm64 recompiler groundwork")
    p.add_argument("--version", action="version", version=f"vice-recomp {VERSION}",
                   help="print the Vice Recomp version and exit")
    p.add_argument("--disasm", dest="file", metavar="FILE",
                   help="decode a raw x86-64 byte file")
    p.add_argument("--run", dest="run_file", metavar="FILE",
                   help="translate a raw x86-64 function and run it (qemu-system-aarch64, or the optional unicorn module); prints R=<guest edi>")
    p.add_argument("--emit-kernel", dest="kernel_file", metavar="FILE",
                   help="translate a raw x86-64 function to a flat aarch64 kernel image (requires --out)")
    p.add_argument("--out", metavar="FILE", help="output file for --emit-kernel")
    p.add_argument("--base", type=lambda s: int(s, 0), default=None,
                   help="guest base address (default: 0 for --disasm, 0x46000000 for --run/--emit-kernel)")
    args = p.parse_args(argv)
    if args.kernel_file:
        if not args.out:
            p.error("--emit-kernel requires --out")
        return _cmd_emit_kernel(args)
    if args.run_file:
        return _cmd_run(args)
    if args.file:
        _cmd_disasm(args)
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
