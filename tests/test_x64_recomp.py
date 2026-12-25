"""Unit tests for tools/x64_recomp.py: the x86-64 -> arm64 static recompiler groundwork.

Two layers are covered:

  * decoder: hand-assembled x86-64 bytes -> Insn fields,
  * end-to-end: a hand-assembled x86-64 function is translated to arm64, packed into a
    flat kernel image and executed under qemu-system-aarch64 with semihosting. The
    runtime prints "R=xxxxxxxx" (the guest edi) which the test compares against an
    expected value.

Every fixture is built byte by byte here; no game files, no third-party packages.
The qemu tests skip cleanly when qemu-system-aarch64 is not installed.

    python -I tests/test_x64_recomp.py
"""
import contextlib
import io
import os
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS_DIR = os.path.join(ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import x64_recomp as x  # noqa: E402

QEMU = os.environ.get(
    "QEMU_AARCH64",
    "/home/nolan/.nix-profile/bin/qemu-system-aarch64"
    if os.path.exists("/home/nolan/.nix-profile/bin/qemu-system-aarch64")
    else shutil.which("qemu-system-aarch64") or "")
HAS_QEMU = bool(QEMU) and os.path.exists(QEMU)

GUEST_VA = 0x46000000
SCRATCH = 0x47100000  # inside the kernel image's RW RAM window, away from ctx/stack


def asm(*hexes):
    return bytes.fromhex("".join(h.replace(" ", "") for h in hexes))


def _qword_store(off, val):
    """mov rax,imm64; mov [rdi+off],rax (rdi already points at SCRATCH)."""
    return "48b8" + (val & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little").hex() + "488947" + f"{off:02x}"


def _vec_setup(a, b, extra=()):
    """rdi=SCRATCH; [rdi]=a (16 bytes); [rdi+16]=b; extra = (offset, qword) stores."""
    parts = ["bf" + SCRATCH.to_bytes(4, "little").hex()]
    for off, data in ((0, a), (16, b)):
        v = int.from_bytes(data, "little")
        parts += [_qword_store(off, v), _qword_store(off + 8, v >> 64)]
    for off, val in extra:
        parts.append(_qword_store(off, val))
    return "".join(parts)


def _load_vec(reg, off):
    """movdqu xmmN,[rdi+off] (off < 128)."""
    return "f30f6f" + f"{0x47 + (reg << 3):02x}{off:02x}"


def _store_vec(reg, off):
    """movdqu [rdi+off],xmmN (off < 128)."""
    return "f30f7f" + f"{0x47 + (reg << 3):02x}{off:02x}"


def _movd_edi(reg=0):
    """movd edi,xmmN."""
    return "660f7e" + f"{0xC7 + (reg << 3):02x}"


# fold the 16 bytes at OUT (three XORs + mov edi,eax + ret); _FOLD_OUT stores xmm0 there first
_FOLD_MEM = "8b4720" + "334724" + "334728" + "33472c" + "89c7" + "c3"
_FOLD_OUT = _store_vec(0, 0x20) + _FOLD_MEM


def _fold128(data):
    """Expected return value of the folding tail: XOR of the four little-endian dwords."""
    v = int.from_bytes(data, "little")
    r = 0
    for _ in range(4):
        r ^= v & 0xFFFFFFFF
        v >>= 32
    return r


class DecodeTests(unittest.TestCase):
    def one(self, code, base=0x1000):
        return x.decode_one(code, 0, len(code), base)

    def test_basic_forms(self):
        ins = self.one(asm("31 c0"))            # xor eax,eax
        self.assertEqual(ins.mnem, "xor")
        self.assertEqual(ins.ops, (("r", 0, 4), ("r", 0, 4, False)))
        self.assertEqual(ins.size, 2)

        ins = self.one(asm("48 89 e5"))         # mov rbp,rsp
        self.assertEqual(ins.mnem, "mov")
        self.assertEqual(ins.ops, (("r", 5, 8), ("r", 4, 8, False)))

        ins = self.one(asm("b8 05 00 00 00"))   # mov eax,5
        self.assertEqual(ins.ops, (("r", 0, 4, False), ("i", 5, 4)))

        ins = self.one(asm("83 c0 03"))         # add eax,3
        self.assertEqual(ins.mnem, "add")
        self.assertEqual(ins.ops, (("r", 0, 4), ("i", 3, 1)))

        ins = self.one(asm("48 b8 88 77 66 55 44 33 22 11"))  # mov rax,imm64
        self.assertEqual(ins.size, 10)
        self.assertEqual(ins.ops, (("r", 0, 8, False), ("i", 0x1122334455667788, 8)))

        ins = self.one(asm("b4 ff"))            # mov ah,-1 (no REX: O-field 4..7 = hi8)
        self.assertEqual(ins.ops, (("r", 0, 1, True), ("i", -1, 1)))

    def test_rex_and_extended_regs(self):
        ins = self.one(asm("4c 89 f8"))         # mov rax,r15
        self.assertEqual(ins.ops, (("r", 0, 8), ("r", 15, 8, False)))
        ins = self.one(asm("41 54"))            # push r12
        self.assertEqual(ins.ops, (("r", 12, 8, False),))

    def test_modrm_mem(self):
        ins = self.one(asm("48 8b 44 24 08"))   # mov rax,[rsp+8]
        m = ins.ops[1][1]
        self.assertEqual(m["base"], 4)
        self.assertIsNone(m["index"])
        self.assertEqual(m["disp"], 8)

        ins = self.one(asm("48 8b 04 b7"))      # mov rax,[rdi+rsi*4]
        m = ins.ops[1][1]
        self.assertEqual(m["base"], 7)
        self.assertEqual(m["index"], 6)
        self.assertEqual(m["scale"], 2)

        ins = self.one(asm("48 8b 05 10 00 00 00"))  # mov rax,[rip+0x10]
        m = ins.ops[1][1]
        self.assertTrue(m["rip"])
        self.assertEqual(m["abs"], 0x1000 + 7 + 0x10)

    def test_branches_and_immediates(self):
        ins = self.one(asm("74 05"))            # jz +5
        self.assertEqual(ins.kind, "branch")
        self.assertEqual(ins.cc, "e")
        self.assertEqual(ins.ops[0], ("a", 0x1007, 0))

        ins = self.one(asm("e9 78 56 34 12"))   # jmp rel32
        self.assertEqual(ins.ops[0], ("a", 0x1000 + 5 + 0x12345678, 0))

        ins = self.one(asm("e8 fc ff ff ff"))   # call -4
        self.assertEqual(ins.kind, "call")
        self.assertEqual(ins.ops[0], ("a", 0x1000 + 5 - 4, 0))

        ins = self.one(asm("c3"))
        self.assertEqual(ins.kind, "ret")

    def test_cmov_setcc_shifts(self):
        ins = self.one(asm("0f 44 c1"))         # cmove eax,ecx
        self.assertEqual(ins.mnem, "cmov")
        self.assertEqual(ins.cc, "e")
        ins = self.one(asm("0f 95 c0"))         # setnz al
        self.assertEqual(ins.mnem, "setcc")
        self.assertEqual(ins.cc, "ne")
        ins = self.one(asm("d3 e0"))            # shl eax,cl
        self.assertEqual(ins.mnem, "shl")
        ins = self.one(asm("c1 e8 04"))         # shr eax,4
        self.assertEqual(ins.mnem, "shr")
        self.assertEqual(ins.ops[1], ("i", 4, 1))

    def test_prefixes(self):
        ins = self.one(asm("66 b8 34 12"))      # mov ax,0x1234
        self.assertEqual(ins.ops, (("r", 0, 2, False), ("i", 0x1234, 2)))
        ins = self.one(asm("f3 a4"))            # rep movsb
        self.assertEqual(ins.mnem, "movs")
        self.assertEqual(ins.rep, "f3")
        ins = self.one(asm("f2 ae"))            # repne scasb
        self.assertEqual(ins.mnem, "scas")
        self.assertEqual(ins.rep, "f2")
        ins = self.one(asm("f3 0f 1e fa"))      # endbr64 (decoded, no crash)
        self.assertEqual(ins.size, 4)

    def test_sse_moves_decode(self):
        ins = self.one(asm("0f 28 c1"))          # movaps xmm0,xmm1
        self.assertEqual((ins.mnem, ins.kind), ("movaps", "simd"))
        self.assertEqual(ins.ops, (("v", 0, 16), ("v", 1, 16)))

        ins = self.one(asm("66 45 0f 6f c1"))    # movdqa xmm8,xmm9 (REX.R + REX.B)
        self.assertEqual(ins.mnem, "movdqa")
        self.assertEqual(ins.ops, (("v", 8, 16), ("v", 9, 16)))

        ins = self.one(asm("f3 0f 10 47 10"))    # movss xmm0,[rdi+0x10]
        self.assertEqual(ins.mnem, "movss")
        self.assertEqual(ins.ops[0], ("v", 0, 16))
        m = ins.ops[1][1]
        self.assertEqual((ins.ops[1][0], m["base"], m["disp"], m["size"]), ("m", 7, 16, 4))

        ins = self.one(asm("66 0f 6e c0"))       # movd xmm0,eax
        self.assertEqual((ins.mnem, ins.kind, ins.ops),
                         ("movd", "simd", (("v", 0, 16), ("r", 0, 4))))
        ins = self.one(asm("66 48 0f 6e c0"))    # movq xmm0,rax
        self.assertEqual((ins.mnem, ins.ops), ("movq", (("v", 0, 16), ("r", 0, 8))))
        ins = self.one(asm("f3 0f 7e 4f 10"))    # movq xmm1,[rdi+0x10]
        self.assertEqual((ins.mnem, ins.ops[0], ins.ops[1][1]["size"]), ("movq", ("v", 1, 16), 8))

    def test_sse_packed_decode(self):
        ins = self.one(asm("66 0f fe 47 10"))    # paddd xmm0,[rdi+0x10]
        self.assertEqual((ins.mnem, ins.kind), ("paddd", "simd"))
        self.assertEqual(ins.ops[0], ("v", 0, 16))
        self.assertEqual(ins.ops[1][1]["size"], 16)

        ins = self.one(asm("66 0f 72 f0 20"))    # pslld xmm0,32
        self.assertEqual((ins.mnem, ins.ops), ("pslld", (("v", 0, 16), ("i", 32, 1))))
        ins = self.one(asm("66 0f 73 d8 04"))    # psrldq xmm0,4
        self.assertEqual(ins.mnem, "psrldq")
        ins = self.one(asm("66 0f 70 47 10 1b"))  # pshufd xmm0,[rdi+0x10],0x1b
        self.assertEqual((ins.mnem, ins.ops[0], ins.ops[2]),
                         ("pshufd", ("v", 0, 16), ("i", 0x1B, 1)))

        ins = self.one(asm("f3 0f 58 c1"))       # addss xmm0,xmm1
        self.assertEqual((ins.mnem, ins.ops), ("addss", (("v", 0, 16), ("v", 1, 4))))
        ins = self.one(asm("66 0f 58 c1"))       # addpd xmm0,xmm1
        self.assertEqual((ins.mnem, ins.ops), ("addpd", (("v", 0, 16), ("v", 1, 16))))

        # an SSE instruction outside the implemented subset stays the generic hazard
        ins = self.one(asm("66 0f 60 c1"))       # punpcklbw xmm0,xmm1
        self.assertEqual((ins.mnem, ins.kind), ("simd", "simd"))

    def test_sse_shift_rex_and_mmx_decode(self):
        # 0F 71/72/73 ignore REX.R for the opcode extension but REX.B extends the target
        ins = self.one(asm("66 44 0f 72 f0 01"))  # pslld xmm0,1 (REX.R set)
        self.assertEqual((ins.mnem, ins.ops), ("pslld", (("v", 0, 16), ("i", 1, 1))))
        ins = self.one(asm("66 41 0f 72 f0 01"))  # pslld xmm8,1 (REX.B set)
        self.assertEqual((ins.mnem, ins.ops), ("pslld", (("v", 8, 16), ("i", 1, 1))))

        # no mandatory prefix: MMX movd/movq are outside the subset and stay a generic hazard
        for hx in ("0f 6e c0", "0f 7e c0"):
            with self.subTest(hx=hx):
                ins = self.one(asm(hx))
                self.assertEqual((ins.mnem, ins.kind), ("simd", "simd"))
                self.assertEqual(ins.size, 3)


def run(code):
    return x.run_result(code, GUEST_VA)


@unittest.skipUnless(HAS_QEMU, "qemu-system-aarch64 not installed")
class ExecTests(unittest.TestCase):
    def test_mov_add_ret(self):
        # mov eax,40; add eax,2; mov edi,eax; ret -> 42
        r, _ = run(asm("b8 28 00 00 00", "83 c0 02", "89 c7", "c3"))
        self.assertEqual(r, 42)

    def test_sub_cmp_jcc_loop(self):
        # sum = 0; ecx = 5; do { sum += ecx } while (--ecx != 0) -> 15
        # mov edi,0; mov ecx,5; L: add edi,ecx; dec ecx; jnz L; ret
        r, _ = run(asm(
            "bf 00 00 00 00",       # mov edi,0
            "b9 05 00 00 00",       # mov ecx,5
            "01 cf",                # L: add edi,ecx
            "ff c9",                # dec ecx
            "75 fa",                # jnz -6
            "c3"))
        self.assertEqual(r, 15)

    def test_unsigned_branch(self):
        # cmp below/above: eax=3 vs 7 -> jb taken -> edi=1
        r, _ = run(asm(
            "b8 03 00 00 00",       # mov eax,3
            "83 f8 07",             # cmp eax,7
            "72 06",                # jb +6
            "bf 02 00 00 00",       # mov edi,2
            "c3",
            "bf 01 00 00 00",       # mov edi,1
            "c3"))
        self.assertEqual(r, 1)

    def test_signed_branch(self):
        # -1 < 7 signed -> jl taken
        r, _ = run(asm(
            "b8 ff ff ff ff",       # mov eax,-1
            "83 f8 07",             # cmp eax,7
            "7c 06",                # jl +6
            "bf 02 00 00 00",       # mov edi,2
            "c3",
            "bf 01 00 00 00",       # mov edi,1
            "c3"))
        self.assertEqual(r, 1)

    def test_call_and_ret(self):
        # 00 call ->0x0c (callee sets edi=9, ret pops the pushed return ->0x05)
        # 05 mov edi,7 ; 0a jmp ->0x12 ; 0c mov edi,9 ; 11 ret ; 12 ret
        r, _ = run(asm(
            "e8 07 00 00 00",       # call +7 -> 0x0c
            "bf 07 00 00 00",       # mov edi,7   (return lands here)
            "eb 06",                # jmp +6 -> 0x12
            "bf 09 00 00 00",       # callee: mov edi,9
            "c3",                   # ret -> guest pc 0x05
            "c3"))                  # end: ret -> sentinel -> exit
        self.assertEqual(r, 7)

    def test_setcc_after_cmp(self):
        # setg al when 9 > 4 -> edi=1
        r, _ = run(asm(
            "b8 09 00 00 00",       # mov eax,9
            "83 f8 04",             # cmp eax,4
            "0f 9f c7",             # setg dil
            "0f b6 ff",             # movzx edi,dil
            "c3"))
        self.assertEqual(r, 1)

    def test_cmov(self):
        # cmovne: equal -> keep old; not-equal -> take new
        r, _ = run(asm(
            "bf 05 00 00 00",       # mov edi,5
            "b8 01 00 00 00",       # mov eax,1
            "83 f8 02",             # cmp eax,2 (ne)
            "bb 2a 00 00 00",       # mov ebx,42
            "0f 45 fb",             # cmovne edi,ebx
            "c3"))
        self.assertEqual(r, 42)

    def test_logic_clears_carry(self):
        # stc then xor (clears CF) -> jae taken -> edi=1
        r, _ = run(asm(
            "f9",                   # stc
            "31 c0",                # xor eax,eax
            "73 06",                # jae +6
            "bf 02 00 00 00",
            "c3",
            "bf 01 00 00 00",
            "c3"))
        self.assertEqual(r, 1)

    def test_adc_chain(self):
        # 64-bit add via adc: lo=0xFFFFFFFF + 1 -> lo 0, carry into hi
        r, _ = run(asm(
            "b8 ff ff ff ff",       # mov eax,-1
            "31 d2",                # xor edx,edx
            "83 c0 01",             # add eax,1   (CF=1)
            "83 d2 00",             # adc edx,0   (edx=1)
            "89 d7",                # mov edi,edx
            "c3"))
        self.assertEqual(r, 1)

    def test_push_pop(self):
        r, _ = run(asm(
            "68 34 12 00 00",       # push 0x1234
            "5f",                   # pop rdi
            "c3"))
        self.assertEqual(r, 0x1234)

    def test_imul(self):
        r, _ = run(asm(
            "b8 06 00 00 00",       # mov eax,6
            "6b c0 07",             # imul eax,eax,7
            "89 c7",                # mov edi,eax
            "c3"))
        self.assertEqual(r, 42)

    def test_shifts(self):
        r, _ = run(asm(
            "b8 01 00 00 00",       # mov eax,1
            "c1 e0 05",             # shl eax,5 -> 32
            "c1 e8 02",             # shr eax,2 -> 8
            "89 c7",
            "c3"))
        self.assertEqual(r, 8)

    def test_shift_sets_carry(self):
        # shr sets CF=last bit out; jb reflects it
        r, _ = run(asm(
            "b8 03 00 00 00",       # mov eax,3
            "d1 e8",                # shr eax,1 -> CF=1
            "72 06",                # jb +6
            "bf 02 00 00 00",
            "c3",
            "bf 01 00 00 00",
            "c3"))
        self.assertEqual(r, 1)

    def test_memory(self):
        # mov [scratch],eax; mov edi,[scratch]
        s = SCRATCH
        r, _ = run(asm(
            "b8 2a 00 00 00",                    # mov eax,42
            "a3 " + s.to_bytes(8, "little").hex(),  # mov [scratch],eax (moffs)
            "a1 " + s.to_bytes(8, "little").hex(),  # mov eax,[scratch]
            "89 c7",
            "c3"))
        self.assertEqual(r, 42)

    def test_lea_and_indexed_mem(self):
        s = SCRATCH
        r, _ = run(asm(
            "bf " + s.to_bytes(4, "little").hex(),   # mov edi,scratch
            "c7 07 63 00 00 00",                      # mov dword [rdi],99
            "be " + (s + 4).to_bytes(4, "little").hex(),  # mov esi,scratch+4
            "c7 06 58 02 00 00",                      # mov dword [rsi],600
            "8b 07",                                   # mov eax,[rdi]   =99
            "03 06",                                   # add eax,[rsi]   +600
            "89 c7",
            "c3"))
        self.assertEqual(r, 699)

    def test_movsx_movzx(self):
        r, _ = run(asm(
            "b1 ff",                # mov cl,-1
            "0f be f9",             # movsx edi,cl -> -1
            "c3"))
        self.assertEqual(r, 0xFFFFFFFF)

    def test_neg_not_inc_dec(self):
        r, _ = run(asm(
            "b8 05 00 00 00",       # mov eax,5
            "f7 d8",                # neg eax -> -5
            "ff c0",                # inc eax -> -4
            "f7 d0",                # not eax -> ~-4 = 3
            "ff c8",                # dec eax -> 2
            "89 c7",
            "c3"))
        self.assertEqual(r, 2)

    def test_div(self):
        r, _ = run(asm(
            "31 d2",                # xor edx,edx
            "b8 e7 03 00 00",       # mov eax,999
            "b9 0a 00 00 00",       # mov ecx,10
            "f7 f1",                # div ecx -> eax=99 edx=9
            "89 c7",
            "c3"))
        self.assertEqual(r, 99)

    def test_rep_movsb(self):
        s = SCRATCH
        dst = SCRATCH + 0x100
        r, _ = run(asm(
            "be " + s.to_bytes(4, "little").hex(),          # mov esi,src
            "c7 06 41 42 43 44",                            # src = 'ABCD'
            "bf " + dst.to_bytes(4, "little").hex(),        # mov edi,dst
            "b9 04 00 00 00",                               # mov ecx,4
            "f3 a4",                                        # rep movsb -> rdi=dst+4
            "8b 7f fc",                                     # mov edi,[rdi-4] = the 4 copied bytes
            "c3"))
        self.assertEqual(r, 0x44434241)

    def test_repne_scasb(self):
        s = SCRATCH
        r, _ = run(asm(
            "bf " + s.to_bytes(4, "little").hex(),          # mov edi,buf
            "c7 07 58 58 51 00",                            # buf = 'XXQ\0'
            "b0 51",                                        # mov al,'Q'
            "b9 05 00 00 00",                               # mov ecx,5
            "f2 ae",                                        # repne scasb
            # found -> rdi = buf+3, ZF=1 -> sete
            "0f 94 c0",                                     # sete al
            "0f b6 f8",                                     # movzx edi,al
            "c3"))
        self.assertEqual(r, 1)

    def test_indirect_jump_via_table(self):
        # jmp rax where rax = target inside the function -> dispatch table lookup
        r, _ = run(asm(
            "48 b8 " + (GUEST_VA + 18).to_bytes(8, "little").hex(),  # mov rax,target (0x12)
            "ff e0",                                                 # jmp rax
            "bf 01 00 00 00",                                        # (skipped)
            "c3",
            "bf 2b 00 00 00",                                        # target: mov edi,43
            "c3"))
        self.assertEqual(r, 43)

    def test_mov_imm64(self):
        # mov r64,imm64 is the only insn with a full 8-byte immediate
        r, _ = run(asm(
            "48 b8 " + (GUEST_VA + 13).to_bytes(8, "little").hex(),  # mov rax,V+13
            "48 8d 78 00",                                           # lea rdi,[rax]
            "48 81 ef " + GUEST_VA.to_bytes(4, "little").hex(),      # sub rdi,GUEST_VA
            "c3"))
        self.assertEqual(r, 13)

    def test_high_byte_regs(self):
        # b4 = mov ah,imm8 (no REX -> reg field 4..7 are the high bytes of regs 0..3)
        r, _ = run(asm(
            "b4 ff",                # mov ah,0xff
            "0f b6 fc",             # movzx edi,ah -> 0xff
            "c3"))
        self.assertEqual(r, 0xFF)

    def test_pushf_popf(self):
        # stc; pushf; clc; popf -> CF restored to 1 -> jb taken
        r, _ = run(asm(
            "f9",                   # stc
            "9c",                   # pushf
            "f8",                   # clc
            "9d",                   # popf
            "72 06",                # jb +6
            "bf 02 00 00 00",
            "c3",
            "bf 01 00 00 00",
            "c3"))
        self.assertEqual(r, 1)

    def test_clc_clears_only_carry(self):
        # stc; clc -> CF=0 -> jb not taken -> edi=2
        r, _ = run(asm(
            "f9",                   # stc
            "f8",                   # clc
            "72 06",                # jb +6
            "bf 02 00 00 00",
            "c3",
            "bf 01 00 00 00",
            "c3"))
        self.assertEqual(r, 2)

    def test_leave_and_frame(self):
        r, _ = run(asm(
            "55",                   # push rbp
            "48 89 e5",             # mov rbp,rsp
            "48 83 ec 10",          # sub rsp,16
            "c7 45 fc 2a 00 00 00", # mov dword [rbp-4],42
            "c9",                   # leave
            "5d",                   # pop rbp
            "bf 2a 00 00 00",       # mov edi,42
            "c3"))
        self.assertEqual(r, 42)

    def test_sse_pxor_movd_zero(self):
        r, _ = run(asm("66 0f ef c0", "66 0f 7e c7", "c3"))
        self.assertEqual(r, 0)

    def test_sse_movd_gpr_roundtrip(self):
        r, _ = run(asm("b8 78 56 34 12", "66 0f 6e c0", "66 0f 7e c7", "c3"))
        self.assertEqual(r, 0x12345678)

    def test_sse_movq_gpr_roundtrip(self):
        r, _ = run(asm("48 b8 88 77 66 55 44 33 22 11",
                       "66 48 0f 6e c0", "66 48 0f 7e c7", "c3"))
        self.assertEqual(r, 0x55667788)

    def test_sse_paddd_register_and_memory(self):
        a = struct.pack("<4I", 1, 2, 3, 4)
        b = struct.pack("<4I", 10, 20, 30, 40)
        expected = _fold128(struct.pack("<4I", 11, 22, 33, 44))
        for reg_form in (True, False):
            with self.subTest(reg_form=reg_form):
                code = _vec_setup(a, b) + _load_vec(0, 0)
                if reg_form:
                    code += _load_vec(1, 16) + "660ffec1"          # paddd xmm0,xmm1
                else:
                    code += "660ffe4710"                           # paddd xmm0,[rdi+0x10]
                r, _ = run(asm(code + _FOLD_OUT))
                self.assertEqual(r, expected)

    def test_sse_paddsb_saturates(self):
        # 0x7f+1 -> 0x7f; 0x80+0x80 -> 0x80; -1 + -128 -> 0x80; 1+2 -> 3
        a = bytes([0x7F, 0x80, 0xFF, 0x01]) + bytes(12)
        b = bytes([0x01, 0x80, 0x80, 0x02]) + bytes(12)
        code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16)
                + "660fecc1" + _movd_edi(0) + "c3")
        r, _ = run(asm(code))
        self.assertEqual(r, 0x0380807F)

    def test_sse_pcmpgtd_matches(self):
        a = struct.pack("<4i", 5, 6, 7, 8)
        b = struct.pack("<4i", 4, 5, 6, 7)
        code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16)
                + "660f66c1" + _movd_edi(0) + "c3")                 # pcmpgtd xmm0,xmm1
        r, _ = run(asm(code))
        self.assertEqual(r, 0xFFFFFFFF)

    def test_sse_pshufd(self):
        a = struct.pack("<4I", 0x11111111, 0x22222222, 0x33333333, 0x44444444)
        code = (_vec_setup(a, bytes(16)) + _load_vec(1, 0)
                + "660f70c11b" + _movd_edi(0) + "c3")                # pshufd xmm0,xmm1,0x1b
        self.assertEqual(run(asm(code))[0], 0x44444444)
        code = _vec_setup(a, bytes(16)) + "660f7047004e" + _movd_edi(0) + "c3"
        self.assertEqual(run(asm(code))[0], 0x33333333)               # memory source, imm 0x4e

    def test_sse_shift_edge_counts(self):
        a = struct.pack("<4I", 0xFFFFFFFF, 0x80000000, 1, 2)
        code = (_vec_setup(a, bytes(16)) + _load_vec(0, 0) + "660f72f020"
                + _movd_edi(0) + "c3")                                # pslld xmm0,32 -> 0
        self.assertEqual(run(asm(code))[0], 0)
        code = (_vec_setup(a, bytes(16)) + _load_vec(0, 0) + "660f72e020"
                + _movd_edi(0) + "c3")                                # psrad xmm0,32 -> sign fill
        self.assertEqual(run(asm(code))[0], 0xFFFFFFFF)

        b = struct.pack("<4I", 0x11111111, 0x22222222, 0x44444444, 0x88888888)
        cases = (("660f73d804", (0x22222222, 0x44444444, 0x88888888, 0)),
                 ("660f73f804", (0, 0x11111111, 0x22222222, 0x44444444)))
        for op, lanes in cases:
            with self.subTest(op=op):
                code = _vec_setup(b, bytes(16)) + _load_vec(0, 0) + op + _FOLD_OUT
                self.assertEqual(run(asm(code))[0], _fold128(struct.pack("<4I", *lanes)))

    def test_sse_scalar_float_preserves_upper_bits(self):
        a = struct.pack("<I3I", 0x3FC00000, 0x11111111, 0x22222222, 0x33333333)  # 1.5 + upper
        b = struct.pack("<I3I", 0x40100000, 0xDEADBEEF, 0xCAFEBABE, 0xFEEDFACE)  # 2.25 + upper
        after_add = struct.pack("<I3I", 0x40700000, 0x11111111, 0x22222222, 0x33333333)  # 3.75
        after_movss = struct.pack("<I3I", 0x40100000, 0x11111111, 0x22222222, 0x33333333)
        cases = [
            (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + "f30f58c1", after_add),
            (_vec_setup(a, b) + _load_vec(0, 0) + "f30f584710", after_add),
            (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + "f30f10c1", after_movss),
            (_vec_setup(a, b) + _load_vec(0, 0) + "f30f104710",
             struct.pack("<I3I", 0x40100000, 0, 0, 0)),          # movss xmm0,[mem] clears bits 127:32
        ]
        for code, vec in cases:
            with self.subTest(code=code[-8:]):
                self.assertEqual(run(asm(code + _FOLD_OUT))[0], _fold128(vec))

        ad = struct.pack("<dQ", 1.5, 0x1122334455667788)
        bd = struct.pack("<d8s", 2.25, b"abcdefgh")
        code = _vec_setup(ad, bd) + _load_vec(0, 0) + _load_vec(1, 16) + "f20f58c1"
        self.assertEqual(run(asm(code + _FOLD_OUT))[0],
                         _fold128(struct.pack("<dQ", 3.75, 0x1122334455667788)))

    def test_sse_packed_float_add(self):
        a = struct.pack("<4f", 1.5, -2.25, 4.0, 0.5)
        b = struct.pack("<4f", 2.0, 3.0, 0.25, -4.0)
        expected = _fold128(struct.pack("<4f", 3.5, 0.75, 4.25, -3.5))
        for reg_form in (True, False):
            code = _vec_setup(a, b) + _load_vec(0, 0)
            code += (_load_vec(1, 16) + "0f58c1") if reg_form else "0f584710"   # addps
            self.assertEqual(run(asm(code + _FOLD_OUT))[0], expected)

    def test_sse_partial_stores_leave_other_bytes(self):
        a = bytes(16)
        b = bytes.fromhex("efcdab8967452301deadbeefcafebabe")
        lo, hi = 0x0807060504030201, 0x1817161514131211
        expects = {
            "f20f114f20": struct.pack("<Q", 0x0123456789ABCDEF) + struct.pack("<Q", hi),  # movsd
            "f30f114f20": (struct.pack("<I", 0x89ABCDEF) + struct.pack("<I", 0x08070605)
                          + struct.pack("<Q", hi)),                                     # movss
        }
        for op, out_bytes in expects.items():
            with self.subTest(op=op):
                code = (_vec_setup(a, b, extra=((0x20, lo), (0x28, hi)))
                        + _load_vec(1, 16) + op + _FOLD_MEM)
                self.assertEqual(run(asm(code))[0], _fold128(out_bytes))

    def test_sse_does_not_touch_flags(self):
        r, _ = run(asm(
            "f9",                   # stc
            "66 0f ef c0",          # pxor xmm0,xmm0
            "72 06",                # jb +6 (must still be taken)
            "bf 02 00 00 00",
            "c3",
            "bf 01 00 00 00",
            "c3"))
        self.assertEqual(r, 1)

    def _fold_bin(self, a, b, ophex):
        code = _vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + ophex + _FOLD_OUT
        return run(asm(code))[0]

    def test_sse_bitwise_golden(self):
        # 128-bit results from an x86-64 oracle; andn/pandn compute (~dst) & src.
        a = bytes.fromhex("f0f0f0f00f0f0f0fffff0000aaaa5555")
        b = bytes.fromhex("ffff0000ff00ff000f0f0f0f5555aaaa")
        cases = (
            ("andps", "0f54c1", "f0f000000f000f000f0f000000000000"),
            ("andpd", "660f54c1", "f0f000000f000f000f0f000000000000"),
            ("pand", "660fdbc1", "f0f000000f000f000f0f000000000000"),
            ("andnps", "0f55c1", "0f0f0000f000f00000000f0f5555aaaa"),
            ("andnpd", "660f55c1", "0f0f0000f000f00000000f0f5555aaaa"),
            ("pandn", "660fdfc1", "0f0f0000f000f00000000f0f5555aaaa"),
            ("orps", "0f56c1", "fffff0f0ff0fff0fffff0f0fffffffff"),
            ("orpd", "660f56c1", "fffff0f0ff0fff0fffff0f0fffffffff"),
            ("por", "660febc1", "fffff0f0ff0fff0fffff0f0fffffffff"),
            ("xorps", "0f57c1", "0f0ff0f0f00ff00ff0f00f0fffffffff"),
            ("xorpd", "660f57c1", "0f0ff0f0f00ff00ff0f00f0fffffffff"),
            ("pxor", "660fefc1", "0f0ff0f0f00ff00ff0f00f0fffffffff"),
        )
        for name, ophex, out in cases:
            with self.subTest(op=name):
                self.assertEqual(self._fold_bin(a, b, ophex), _fold128(bytes.fromhex(out)))

    def test_sse_packed_integer_golden(self):
        # 128-bit results from an x86-64 oracle: wrapping/saturating add/sub, min/max,
        # average, compares and the sub word/dword/qword emitters.
        a = bytes.fromhex("00017f80ff10fe55aa33cc0ff0817e40")
        b = bytes.fromhex("01ff0180017f02aa55cc33f00f7f80c0")
        cases = (
            ("paddb", "660ffcc1", "01008000008f00ffffffffffff00fe00"),
            ("paddw", "660ffdc1", "0100800000900000ffffffffff00fe00"),
            ("paddd", "660ffec1", "0100810000900000ffffffffff00ff00"),
            ("paddq", "660fd4c1", "0100810001900000ffffffffff00ff00"),
            ("psubb", "660ff8c1", "ff027e00fe91fcab5567991fe102fe80"),
            ("psubw", "660ff9c1", "ff017e00fe91fcab5567991fe102fe7f"),
            ("psubd", "660ffac1", "ff017d00fe91fbab5567981fe102fe7f"),
            ("psubq", "660ffbc1", "ff017d00fe91fbab5567981fe002fe7f"),
            ("paddsb", "660fecc1", "01007f80007f00ffffffffffff00fe00"),
            ("paddsw", "660fedc1", "01000080ff7f0000ffffffffff00fe00"),
            ("paddusb", "660fdcc1", "01ff80ffff8ffffffffffffffffffeff"),
            ("paddusw", "660fddc1", "ffffffff0090ffffffffffffffffffff"),
            ("psubsb", "660fe8c1", "ff027e00fe91fc7f8067991fe1807f7f"),
            ("psubsw", "660fe9c1", "ff017e00fe91ff7f5567991f0080fe7f"),
            ("psubusb", "660fd8c1", "00007e00fe00fc0055009900e1020000"),
            ("psubusw", "660fd9c1", "00007e000000000000000000e1020000"),
            ("pminub", "660fdac1", "00010180011002555533330f0f7f7e40"),
            ("pmaxub", "660fdec1", "01ff7f80ff7ffeaaaaccccf0f08180c0"),
            ("pminsw", "660feac1", "01ff0180ff1002aa55cc33f0f08180c0"),
            ("pmaxsw", "660feec1", "00017f80017ffe55aa33cc0f0f7f7e40"),
            ("pavgb", "660fe0c1", "01804080804880808080808080807f80"),
            ("pavgw", "660fe3c1", "01804080004800800080008080807f80"),
            ("pcmpeqb", "660f74c1", "000000ff000000000000000000000000"),
            ("pcmpeqw", "660f75c1", "00000000000000000000000000000000"),
            ("pcmpeqd", "660f76c1", "00000000000000000000000000000000"),
            ("pcmpgtb", "660f64c1", "00ffff00000000ff00ff00ff0000ffff"),
            ("pcmpgtw", "660f65c1", "ffffffff0000ffffffffffff0000ffff"),
            ("pcmpgtd", "660f66c1", "ffffffffffffffffffffffffffffffff"),
        )
        for name, ophex, out in cases:
            with self.subTest(op=name):
                self.assertEqual(self._fold_bin(a, b, ophex), _fold128(bytes.fromhex(out)))

    def test_sse_shift_golden(self):
        a = bytes.fromhex("817f01ff8040f00faa5533cc0ff07e80")
        b = bytes(16)
        cases = (
            ("psllw3", "660f71f003", "08fc08f80004807f50ad98617880f003"),
            ("psrlw3", "660f71d003", "f00fe01f1008fe01b50a8619011e0f10"),
            ("psraw3", "660f71e003", "f00fe0ff1008fe01b50a86f901fe0ff0"),
            ("pslld5", "660f72f005", "20f02fe0001008fe40b56a86e001de0f"),
            ("psrld5", "660f72d005", "fc0bf80704827f00ad9a610680f70304"),
            ("psrad5", "660f72e005", "fc0bf8ff04827f00ad9a61fe80f703fc"),
            ("psllq1", "660f73f001", "02ff02fe0181e01f54ab66981fe0fd00"),
            ("psrlq5", "660f73d005", "fc0bf80704827f00ad9a617e80f70304"),
            ("psraw8", "660f71e008", "7f00ffff40000f005500ccfff0ff80ff"),
            ("psraw12", "660f71e00c", "0700ffff040000000500fcfffffff8ff"),
        )
        for name, ophex, out in cases:
            with self.subTest(op=name):
                self.assertEqual(self._fold_bin(a, b, ophex), _fold128(bytes.fromhex(out)))

    def test_sse_shift_rex_r_ignored(self):
        # 66 44 0f 72 f0 01: REX.R is ignored by the 0F 72 group, so this is pslld xmm0,1
        a = struct.pack("<4I", 0x80000001, 1, 2, 3)
        code = _vec_setup(a, bytes(16)) + _load_vec(0, 0) + "66440f72f001" + _FOLD_OUT
        self.assertEqual(run(asm(code))[0], _fold128(struct.pack("<4I", 2, 2, 4, 6)))

    def test_sse_float_golden(self):
        # Packed and scalar float/double arithmetic, including sub/div/sqrt and scalar
        # upper-lane preservation; results from an x86-64 oracle.
        af = bytes.fromhex("0000c03f000010c0000080400000003f")
        bf = bytes.fromhex("00000040000040400000803e000080c0")
        apd = bytes.fromhex("000000000000f83f0000000000001e40")
        bpd = bytes.fromhex("0000000000000240000000000000e0bf")
        ass = bytes.fromhex("0000c03f111111112222222233333333")
        bss = bytes.fromhex("00000040efbeaddebebafecacefaedfe")
        asd = bytes.fromhex("000000000000f83f8877665544332211")
        bsd = bytes.fromhex("00000000000002406162636465666768")
        groups = (
            ("ps", af, bf, (
                ("subps", "0f5cc1", "000000bf0000a8c00000704000009040"),
                ("mulps", "0f59c1", "000040400000d8c00000803f000000c0"),
                ("divps", "0f5ec1", "0000403f000040bf00008041000000be"),
            )),
            ("sqrtps", af, bytes.fromhex("00000040000040400000803e00008040"), (
                ("sqrtps", "0f51c1", "f304b53fd7b3dd3f0000003f00000040"),
            )),
            ("pd", apd, bpd, (
                ("subpd", "660f5cc1", "000000000000e8bf0000000000002040"),
                ("mulpd", "660f59c1", "0000000000000b400000000000000ec0"),
                ("divpd", "660f5ec1", "555555555555e53f0000000000002ec0"),
            )),
            ("sqrtpd", apd, bytes.fromhex("0000000000000240000000000000d03f"), (
                ("sqrtpd", "660f51c1", "000000000000f83f000000000000e03f"),
            )),
            ("ss", ass, bss, (
                ("subss", "f30f5cc1", "000000bf111111112222222233333333"),
                ("mulss", "f30f59c1", "00004040111111112222222233333333"),
                ("divss", "f30f5ec1", "0000403f111111112222222233333333"),
            )),
            ("sqrtss", ass, bytes.fromhex("00000040aaaaaaaabbbbbbbbcccccccc"), (
                ("sqrtss", "f30f51c1", "f304b53f111111112222222233333333"),
            )),
            ("sd", asd, bsd, (
                ("subsd", "f20f5cc1", "000000000000e8bf8877665544332211"),
                ("mulsd", "f20f59c1", "0000000000000b408877665544332211"),
                ("divsd", "f20f5ec1", "555555555555e53f8877665544332211"),
            )),
            ("sqrtsd", asd, bsd, (
                ("sqrtsd", "f20f51c1", "000000000000f83f8877665544332211"),
            )),
        )
        for name, a, b, cases in groups:
            for opname, ophex, out in cases:
                with self.subTest(op=f"{name}:{opname}"):
                    self.assertEqual(self._fold_bin(a, b, ophex), _fold128(bytes.fromhex(out)))


class SseTranslateTests(unittest.TestCase):
    """Every supported legacy SSE form must translate without an unhandled-insn stub."""

    def one(self, hx):
        tr = x.translate_function(asm(hx), GUEST_VA)
        self.assertEqual(tr.stats["unhandled"], [], hx)
        self.assertEqual(tr.stats["insns"], 1, hx)
        return tr

    def test_moves_translate(self):
        for hx in (
            "0f28c1", "660f6f0424", "f30f6f4c2408", "0f10c1", "660f11c1",
            "f30f10c1", "f20f10c1", "f30f11c1", "f20f11c1", "f30f114f10", "f20f114f10",
            "660f6ec0", "660f7ec0", "66480f6ec0", "66480f7ec0", "f30f7ec1",
            "f30f7e4f10", "660fd6c1", "660fd64f10",
        ):
            with self.subTest(hx=hx):
                self.one(hx)

    def test_logic_and_packed_integer_translate(self):
        ops = [
            "0f54c1", "660f55c1", "0f56c1", "660f57c1",
            "660fdbc1", "660fdfc1", "660febc1", "660fefc1",
            "660f64c1", "660f65c1", "660f66c1", "660f74c1", "660f75c1", "660f76c1",
            "660ffcc1", "660ffdc1", "660ffec1", "660fd4c1",
            "660ff8c1", "660ff9c1", "660ffac1", "660ffbc1",
            "660fecc1", "660fedc1", "660fdcc1", "660fddc1",
            "660fe8c1", "660fe9c1", "660fd8c1", "660fd9c1",
            "660fdac1", "660fdec1", "660feac1", "660feec1", "660fe0c1", "660fe3c1",
        ]
        for hx in ops:
            with self.subTest(hx=hx):
                self.one(hx)

    def test_float_and_shuffle_translate(self):
        ops = [
            "0f58c1", "660f58c1", "f30f58c1", "f20f58c1",
            "0f5cc1", "660f5cc1", "f30f5cc1", "f20f5cc1",
            "0f59c1", "660f59c1", "f30f59c1", "f20f59c1",
            "0f5ec1", "660f5ec1", "f30f5ec1", "f20f5ec1",
            "0f51c1", "660f51c1", "f30f51c1", "f20f51c1",
            "660f70c11b", "660f704710e4",
        ]
        for hx in ops:
            with self.subTest(hx=hx):
                self.one(hx)

    def test_shift_forms_translate(self):
        for hx in (
            "660f71f001", "660f71d001", "660f71e001",
            "660f72f001", "660f72d001", "660f72e001",
            "660f73f001", "660f73d001", "660f73f801", "660f73d801",
            "660f72f000", "660f72f0ff", "660f73d8ff",
            "66440f72f001", "66410f72f001",
        ):
            with self.subTest(hx=hx):
                self.one(hx)

    def test_unsupported_sse_stays_unhandled(self):
        # punpcklbw and no-prefix MMX movd/movq are outside the subset: generic hazards, no crash
        for hx in ("66 0f 60 c1", "0f 6e c0", "0f 7e c0"):
            with self.subTest(hx=hx):
                tr = x.translate_function(asm(hx), GUEST_VA)
                self.assertEqual(tr.stats["insns"], 0)
                self.assertEqual(len(tr.stats["unhandled"]), 1)
                self.assertIn("simd", tr.stats["unhandled"][0])


class CliTests(unittest.TestCase):
    """The raw-byte-file CLI entry points (fixtures are hand-assembled, no game data)."""

    def _write(self, directory, name, code):
        path = os.path.join(directory, name)
        with open(path, "wb") as f:
            f.write(code)
        return path

    def test_disasm(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "f.bin", asm("31 c0 c3"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = x.main(["--disasm", path])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("xor", text)
        self.assertIn("ret", text)

    def test_emit_kernel(self):
        code = asm("66 0f ef c0 66 0f 7e c7 c3")     # pxor xmm0,xmm0; movd edi,xmm0; ret
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", code)
            dst = os.path.join(d, "kernel.bin")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = x.main(["--emit-kernel", src, "--out", dst])
            self.assertEqual(rc, 0)
            self.assertIn("3 translated, 0 unhandled", out.getvalue())
            self.assertGreater(os.path.getsize(dst), len(code))

    def test_emit_kernel_requires_out(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", asm("c3"))
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    x.main(["--emit-kernel", src])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--out", err.getvalue())

    def test_emit_kernel_unhandled_is_exit_1(self):
        code = asm("66 0f 60 c1 c3")                # punpcklbw (outside the subset); ret
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", code)
            dst = os.path.join(d, "kernel.bin")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = x.main(["--emit-kernel", src, "--out", dst])
            self.assertEqual(rc, 1)
            self.assertIn("unhandled", out.getvalue() + err.getvalue())
            self.assertTrue(os.path.exists(dst))

    @unittest.skipUnless(HAS_QEMU, "qemu-system-aarch64 not installed")
    def test_run_prints_result(self):
        code = asm("b8 78 56 34 12 66 0f 6e c0 66 0f 7e c7 c3")
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", code)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = x.main(["--run", src])
        self.assertEqual(rc, 0)
        self.assertIn("R=12345678", out.getvalue())


if __name__ == "__main__":
    unittest.main()
