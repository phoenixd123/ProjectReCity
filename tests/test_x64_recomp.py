"""Unit tests for tools/x64_recomp.py: the x86-64 -> arm64 static recompiler groundwork.

Two layers are covered:

  * decoder: hand-assembled x86-64 bytes -> Insn fields,
  * end-to-end: a hand-assembled x86-64 function is translated to arm64, packed into a
    flat kernel image and executed under qemu-system-aarch64 with semihosting (or, when
    QEMU is absent, the built-in Unicorn runner). The runtime prints "R=xxxxxxxx" (the
    guest edi) which the test compares against an expected value.

Every fixture is built byte by byte here; no game files, no third-party packages. The
qemu tests use qemu-system-aarch64 or the optional `unicorn` package and skip cleanly
when neither is installed.

    python -I tests/test_x64_recomp.py
"""
import contextlib
import importlib.util
import io
import os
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

HAS_QEMU = x.find_qemu() is not None          # one lookup, shared with the tool and the build
HAS_UNICORN = importlib.util.find_spec("unicorn") is not None
HAS_RUNNER = HAS_QEMU or HAS_UNICORN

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
        ins = self.one(asm("66 0f 3a 61 c1 00"))  # pcmpestri xmm0,xmm1,0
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

    def test_sse_ext_decode_forms(self):
        ins = self.one(asm("66 0f 38 00 c1"))     # pshufb xmm0,xmm1
        self.assertEqual((ins.mnem, ins.kind, ins.ops), ("pshufb", "simd", (("v", 0, 16), ("v", 1, 16))))
        ins = self.one(asm("66 0f 38 00 47 10"))  # pshufb xmm0,[rdi+0x10]
        self.assertEqual((ins.ops[1][0], ins.ops[1][1]["size"]), ("m", 16))
        ins = self.one(asm("66 0f 3a 0c c1 05"))  # blendps xmm0,xmm1,5
        self.assertEqual((ins.mnem, ins.ops[2]), ("blendps", ("i", 5, 1)))
        ins = self.one(asm("66 0f 3a 0f c1 a5"))  # palignr xmm0,xmm1,0xa5
        self.assertEqual((ins.mnem, ins.ops[2]), ("palignr", ("i", 0xA5, 1)))
        ins = self.one(asm("66 0f 3a 40 c1 2a"))  # dpps xmm0,xmm1,0x2a
        self.assertEqual((ins.mnem, ins.ops[2]), ("dpps", ("i", 0x2A, 1)))
        ins = self.one(asm("66 0f 3a 41 c1 33"))  # dppd xmm0,xmm1,0x33
        self.assertEqual((ins.mnem, ins.ops[2]), ("dppd", ("i", 0x33, 1)))
        ins = self.one(asm("66 0f 3a 42 c1 05"))  # mpsadbw xmm0,xmm1,5
        self.assertEqual((ins.mnem, ins.ops[2]), ("mpsadbw", ("i", 5, 1)))
        ins = self.one(asm("66 0f 38 41 c1"))     # phminposuw xmm0,xmm1
        self.assertEqual((ins.mnem, ins.kind, len(ins.ops)), ("phminposuw", "simd", 2))
        ins = self.one(asm("66 0f 38 14 c1"))     # blendvps xmm0,xmm1
        self.assertEqual(ins.mnem, "blendvps")
        ins = self.one(asm("66 0f 38 17 c1"))     # ptest xmm0,xmm1
        self.assertEqual((ins.mnem, ins.kind), ("ptest", "simd"))
        ins = self.one(asm("0f 2f c1"))           # comiss xmm0,xmm1
        self.assertEqual((ins.mnem, ins.ops[1]), ("comiss", ("v", 1, 4)))
        ins = self.one(asm("66 0f 2e c1"))        # ucomisd xmm0,xmm1
        self.assertEqual((ins.mnem, ins.ops[1]), ("ucomisd", ("v", 1, 8)))
        ins = self.one(asm("66 48 0f 3a 16 c8 01"))  # pextrq rax,xmm1,1 (REX.W pextrd)
        self.assertEqual((ins.ops[0], ins.ops[2]), (("r", 0, 8), ("i", 1, 1)))
        ins = self.one(asm("66 48 0f 3a 22 c8 01"))  # pinsrq xmm1,rax,1 (REX.W pinsrd)
        self.assertEqual((ins.ops[0], ins.ops[1]), (("v", 1, 16), ("r", 0, 8)))
        ins = self.one(asm("66 0f 38 20 47 10"))  # pmovsxbw xmm0,[rdi+0x10]
        self.assertEqual((ins.mnem, ins.ops[1][1]["size"]), ("pmovsxbw", 8))
        ins = self.one(asm("f2 0f 12 c1"))        # movddup xmm0,xmm1
        self.assertEqual((ins.mnem, ins.ops[1]), ("movddup", ("v", 1, 8)))
        ins = self.one(asm("0f 12 c1"))           # movhlps xmm0,xmm1
        self.assertEqual(ins.mnem, "movhlps")
        ins = self.one(asm("66 0f 3a 21 c1 9d"))  # insertps xmm0,xmm1,0x9d
        self.assertEqual((ins.mnem, ins.ops[1], ins.ops[2]), ("insertps", ("v", 1, 4), ("i", 0x9D, 1)))
        ins = self.one(asm("f2 0f 70 c1 1b"))     # pshuflw xmm0,xmm1,0x1b
        self.assertEqual(ins.mnem, "pshuflw")
        for hx in ("f3 0f b8 c0", "f3 48 0f b8 c1", "f3 0f b8 47 10"):
            with self.subTest(hx=hx):
                ins = self.one(asm(hx))           # popcnt r32 / r64 / m32
                self.assertEqual((ins.mnem, ins.kind), ("popcnt", "alu"))


def run(code):
    return x.run_result(code, GUEST_VA)


@unittest.skipUnless(HAS_RUNNER, "needs qemu-system-aarch64 or the unicorn package")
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

    def test_imm_sign_extension(self):
        # imm8 / imm32 operands are sign-extended for 32- and 64-bit ALU forms
        cases = [
            ("b8 05 00 00 00 83 c0 ff 89 c7 c3", 4),                        # add eax,-1
            ("b8 ff ff ff ff 83 f8 ff 0f 94 c0 0f b6 f8 c3", 1),             # cmp eax,-1 ==
            ("31 c0 48 f7 c0 ff ff ff ff 0f 94 c0 0f b6 f8 c3", 1),          # test rax,-1
            ("b8 0a 00 00 00 f9 83 d0 fb 89 c7 c3", 6),                      # adc eax,-5 + CF
            ("b8 0a 00 00 00 f9 83 d8 ff 89 c7 c3", 10),                     # sbb eax,-1
            ("b8 ff ff ff 7f 83 f8 ff 0f 90 c0 0f b6 f8 c3", 1),             # cmp eax,-1 overflows
            ("48 b8 ff ff ff ff ff ff ff ff 48 83 c0 01 89 c7 c3", 0),       # add rax,-1
            ("48 c7 c0 ff ff ff ff 89 c7 c3", 0xFFFFFFFF),                  # mov rax,-1 sign-extends
            ("48 b8 00 00 00 01 f0 ff ff ff 48 25 ff ff ff ff 89 c7 c3", 0x01000000),  # and rax,-1
            ("48 b8 00 00 00 01 f0 ff ff ff 48 83 c8 ff 89 c7 c3", 0xFFFFFFFF),       # or rax,-1
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_shift_rotate_flags(self):
        cap = _gflag_seq() + "89 cf c3"
        cases = [
            ("48 b8 00 00 00 00 00 00 00 80 48 d1 e0 0f 92 c0 0f b6 f8 c3", 1),  # shl rax,1 CF
            ("b8 03 00 00 00 48 d1 e8 0f 92 c0 0f b6 f8 c3", 1),                 # shr rax,1 CF
            ("b8 00 00 00 80 d1 e0 0f 90 c0 0f b6 f8 c3", 1),                    # shl eax,1 OF
            ("b8 00 00 00 60 c1 e0 02" + cap, 0x0D),                             # shl eax,2 CG
            ("b8 03 00 00 00 c1 e8 02" + cap, 0x07),                             # shr eax,2
            ("b8 00 00 00 80 c1 f8 1f" + cap, 0x0C),                             # sar eax,31
            ("b8 01 00 00 00 39 c0 c1 e0 00" + cap, 0x06),                       # shl eax,0 keeps flags
            ("b8 01 00 00 00 39 c0 b9 00 00 00 00 d3 e0" + cap, 0x06),           # shl eax,cl=0 keeps
            ("f9 b9 00 00 00 00 b8 7b 00 00 00 d3 e0 0f 92 c0 0f b6 f8 c3", 1),  # shl cl=0 keeps CF=1
            ("b8 00 00 00 80 b9 01 00 00 00 d3 e0" + cap, 0x18),                 # shl eax,cl=1
            ("b8 00 00 00 60 b9 02 00 00 00 d3 e0" + cap, 0x0F),                 # shl eax,cl=2
            ("b8 03 00 00 00 b9 02 00 00 00 d3 e8" + cap, 0x09),                 # shr eax,cl=2
            ("b8 00 00 00 80 39 c0 d1 c0" + cap, 0x17),                          # rol eax,1 keeps ZF/PF
            ("b8 05 00 00 00 39 c0 c1 c8 02" + cap, 0x16),                       # ror eax,2
            ("b8 01 00 00 00 39 c0 b9 00 00 00 00 d3 c8" + cap, 0x06),           # ror eax,cl=0 keeps
            ("b8 00 00 00 80 39 c0 b9 01 00 00 00 d3 c0" + cap, 0x18),           # rol eax,cl=1
            ("b8 05 00 00 00 39 c0 b9 02 00 00 00 d3 c8" + cap, 0x18),           # ror eax,cl=2
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_inc_dec_neg_flags(self):
        cap = _gflag_seq() + "89 cf c3"
        cases = [
            ("b8 7f 00 00 00 fe c0" + cap, 0x18),                        # inc al -> 0x80 (SF,OF)
            ("b8 ff ff 00 00 66 ff c0" + cap, 0x06),                     # inc ax -> 0 (ZF,PF)
            ("f9 b8 00 00 00 00 ff c8" + cap, 0x0D),                     # dec eax keeps CF=1
            ("b8 00 00 00 00 f7 d8" + cap, 0x06),                        # neg 0
            ("b8 00 00 00 80 f7 d8" + cap, 0x1D),                        # neg INT_MIN
            ("b8 0f 00 00 00 ff c0 9f 0f b6 c4 89 c7 c3", 0x12),         # inc eax AF via lahf
            ("b8 01 00 00 00 f7 d8 9f 0f b6 c4 89 c7 c3", 0x97),         # neg 1 via lahf
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_flag_barriers_lahf_sahf_pushf(self):
        cap = _gflag_seq() + "89 cf c3"
        cases = [
            ("b8 f0 f0 f0 f0 83 c8 ff 89 c7 c3", 0xFFFFFFFF),                 # or eax,-1
            ("b8 f0 f0 f0 f0 83 c8 ff" + cap, 0x0C),
            ("b8 01 00 00 00 bb 07 00 00 00 39 d8" + cap, 0x0D),              # cmp 1,7
            ("b8 05 00 00 00 bb 05 00 00 00 39 d8" + cap, 0x06),              # cmp 5,5
            ("b8 ff ff ff 7f 83 c0 01" + cap, 0x1C),                          # add overflow
            ("b8 01 00 00 00 bb 07 00 00 00 39 d8 f3 0f 51 c1" + cap, 0x0D),  # sqrtss keeps flags
            ("b8 01 00 00 00 bb 07 00 00 00 39 d8 b9 00 00 00 00 ff c1" + cap, 0x02),  # inc keeps CF
            ("b8 00 c3 00 00 9e" + cap, 0x0B),                                # sahf
            ("b8 00 d5 00 00 9e 9f 0f b6 c4 89 c7 c3", 0xD7),                 # sahf; lahf roundtrip
            ("b8 01 00 00 00 bb 07 00 00 00 39 d8 9f 0f b6 c4 89 c7 c3", 0x97),  # lahf after cmp
            ("b8 01 00 00 00 bb 07 00 00 00 39 d8 9c 58 89 c7 c3", 0x297),    # pushfq after cmp
            ("b8 0f 0f 00 00 f3 0f b8 c8 9f 0f b6 c4 89 c7 c3", 0x02),        # popcnt; lahf (bit1=1)
            ("b8 00 08 00 00 50 9d 9c 58 89 c7 c3", 0xA02),                   # popfq OF; pushfq
            ("b8 00 08 00 00 50 9d 0f 90 c0 0f b6 f8 c3", 1),                 # popfq OF; seto
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_imul_flags_and_three_operand(self):
        cases = [
            ("b8 00 00 01 00 f7 e8 0f 90 c0 0f b6 f8 c3", 1),                   # imul eax overflow
            ("b8 00 00 01 00 bb 01 00 00 00 0f af c3 0f 90 c0 0f b6 f8 c3", 0),  # imul eax,ebx no ov
            ("b8 0a 00 00 00 6b c0 14 89 c7 c3", 200),                          # imul eax,eax,20
            ("b8 fd ff ff ff bb 07 00 00 00 0f af c3 89 c7 c3", 0xFFFFFFEB),   # imul eax,ebx (-3*7)
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_loop_loope_loopne(self):
        cap = _gflag_seq() + "89 cf c3"
        self.assertEqual(run(asm("b9 03 00 00 00 31 c0 39 c0 e1 fc" + cap))[0], 0x06)   # loope taken
        self.assertEqual(run(asm("b8 01 00 00 00 bb 02 00 00 00 b9 03 00 00 00 39 d8 e1 fc" + cap))[0], 0x0F)
        self.assertEqual(run(asm("31 c0 b9 04 00 00 00 01 c8 e2 fc 89 c7 c3"))[0], 10)
        self.assertEqual(run(asm("31 c0 b9 05 00 00 00 ff c0 e0 fc 89 c7 c3"))[0], 5)

    def test_nop_forms_decode(self):
        for code in ("b8 2a 00 00 00 90 89 c7 c3",
                     "b8 2a 00 00 00 0f 1f 00 66 0f 1f 44 00 00 0f 1f 80 00 00 00 00 89 c7 c3"):
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], 42)

    def test_setcc_and_cmov_conditions(self):
        # cmp eax=1, ebx=7: 1-7 = 0xFFFFFFFA -> o=0 b=1 e=0 s=1 p=1 l=1 (and inverses)
        sub_expected = {
            "0f 90 c0": 0, "0f 91 c0": 1, "0f 92 c0": 1, "0f 93 c0": 0,
            "0f 94 c0": 0, "0f 95 c0": 1, "0f 96 c0": 1, "0f 97 c0": 0,
            "0f 98 c0": 1, "0f 99 c0": 0, "0f 9a c0": 1, "0f 9b c0": 0,
            "0f 9c c0": 1, "0f 9d c0": 0, "0f 9e c0": 1, "0f 9f c0": 0,
        }
        # and eax=1, ebx=3 -> 1: o=0 b=0 e=0 s=0 p=0 (logic kind: OF=CF=0)
        logic_expected = {
            "0f 90 c0": 0, "0f 91 c0": 1, "0f 92 c0": 0, "0f 93 c0": 1,
            "0f 94 c0": 0, "0f 95 c0": 1, "0f 96 c0": 0, "0f 97 c0": 1,
            "0f 98 c0": 0, "0f 99 c0": 1, "0f 9a c0": 0, "0f 9b c0": 1,
            "0f 9c c0": 0, "0f 9d c0": 1, "0f 9e c0": 0, "0f 9f c0": 1,
        }
        for producer, table in (("b8 01 00 00 00 bb 07 00 00 00 39 d8", sub_expected),
                                ("b8 01 00 00 00 bb 03 00 00 00 21 d8", logic_expected)):
            for op, expected in table.items():
                with self.subTest(producer=producer[-2:], op=op):
                    code = producer + " " + op + " 0f b6 f8 c3"   # movzx edi,al; ret
                    self.assertEqual(run(asm(code))[0], expected)

    def test_cmov_after_barrier(self):
        self.assertEqual(run(asm("b8 05 00 00 00 bb 07 00 00 00 39 d8 f3 0f 51 c1 0f 4c c3 89 c7 c3"))[0], 7)  # cmovl
        self.assertEqual(run(asm("b8 05 00 00 00 bb 07 00 00 00 39 d8 0f 4f c3 89 c7 c3"))[0], 5)       # cmovg no
        self.assertEqual(run(asm("b8 05 00 00 00 bb 07 00 00 00 39 d8 0f 42 c3 89 c7 c3"))[0], 7)       # cmovb
        self.assertEqual(run(asm("b8 05 00 00 00 bb 07 00 00 00 39 d8 0f 4b c3 89 c7 c3"))[0], 7)       # cmovnp
        self.assertEqual(run(asm("b8 01 00 00 00 bb 03 00 00 00 21 d8 0f 46 c3 89 c7 c3"))[0], 1)       # cmovbe
        self.assertEqual(run(asm("b8 01 00 00 00 bb 03 00 00 00 21 d8 0f 4f c3 89 c7 c3"))[0], 3)       # cmovg

    def test_rep_cmps_scas_flags(self):
        cap = _gflag_seq() + "89 cf c3"
        b = "bf " + SCRATCH.to_bytes(4, "little").hex()
        mismatch = (b + " c7 07 62 61 63 00 c7 47 04 62 61 64 00"
                    + " 48 89 fe 48 8d 7f 04 b9 03 00 00 00 f3 a6" + cap)
        equal = (b + " c7 07 62 61 63 00 c7 47 04 62 61 63 00"
                 + " 48 89 fe 48 8d 7f 04 b9 03 00 00 00 f3 a6" + cap)
        scas = b + " c7 07 61 62 78 00 b8 78 00 00 00 b9 03 00 00 00 f3 ae" + cap
        self.assertEqual(run(asm(mismatch))[0], 0x0D)   # 'c'-'d' = -1: CF,PF,SF; rcx=0
        self.assertEqual(run(asm(equal))[0], 0x06)      # last compare equal: ZF,PF
        self.assertEqual(run(asm(scas))[0], 0x06)       # 'x'-'a': PF only; rcx=2

    def test_shift_rotate_8_16_bit(self):
        # 8/16-bit shifts/rotates compute on the compact operand, not a 32-bit lane
        cases = [
            ("b0 80 c0 f8 01 0f b6 f8 c3", 0xC0),                        # sar al,1 of 0x80
            ("b0 01 c0 c8 01 0f b6 f8 c3", 0x80),                        # ror al,1 of 1
            ("b0 81 c0 c0 01 0f b6 f8 c3", 0x03),                        # rol al,1 of 0x81
            ("b0 81 c0 c0 08 0f b6 f8 c3", 0x81),                        # rol al,8 (identity)
            ("66 b8 00 80 66 c1 f8 01 0f b7 f8 c3", 0xC000),             # sar ax,1 of 0x8000
            ("66 b8 01 80 66 c1 c0 01 0f b7 f8 c3", 0x0003),             # rol ax,1 of 0x8001
            ("66 b8 34 12 66 c1 e8 04 0f b7 f8 c3", 0x0123),             # shr ax,4
            ("66 b8 34 12 b9 04 00 00 00 66 d3 e0 0f b7 f8 c3", 0x2340), # shl ax,cl=4
            ("b0 81 b9 03 00 00 00 d2 c8 0f b6 f8 c3", 0x30),            # ror al,cl=3
            ("b0 80 b9 03 00 00 00 d2 f8 0f b6 f8 c3", 0xF0),            # sar al,cl=3
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_shift_rotate_8_16_flags(self):
        cap = _gflag_seq() + "89 cf c3"
        p8 = "b8 01 00 00 00 39 c0 b0 "   # cmp eax,eax -> ZF=1,PF=1; then mov al,imm
        p16 = "b8 01 00 00 00 39 c0 66 b8 "
        cases = [
            (p8 + "10 c0 e0 04" + cap, 0x17),              # shl al,4 0x10: CF,ZF,PF,OF
            (p8 + "81 c0 e0 07" + cap, 0x18),              # shl al,7 0x81: SF,OF
            (p8 + "81 c0 e0 08" + cap, 0x17),              # shl al,8 0x81: count == width
            (p8 + "80 c0 c0 08" + cap, 0x16),              # rol al,8 0x80: OF, kept ZF,PF
            (p8 + "80 c0 c8 08" + cap, 0x17),              # ror al,8 0x80: CF,OF, kept ZF,PF
            (p8 + "80 c0 c0 01" + cap, 0x17),              # rol al,1 0x80
            (p8 + "80 c0 e8 02" + cap, 0x00),              # shr al,2 0x80
            (p8 + "80 c0 f8 08" + cap, 0x0D),              # sar al,8 0x80
            (p16 + "ff 00 66 c1 e0 08" + cap, 0x1C),       # shl ax,8 0xff
            (p16 + "00 80 66 c1 f8 08" + cap, 0x08),       # sar ax,8 0x8000
            (p16 + "00 80 66 c1 c8 10" + cap, 0x17),       # ror ax,16 0x8000
            (p8 + "80 b9 08 00 00 00 d2 c0" + cap, 0x1E),  # rol al,cl=8 (flags 0x16 + ecx 8)
            (p8 + "80 b9 02 00 00 00 d2 e0" + cap, 0x08),  # shl al,cl=2 (flags 0x6 + ecx 2)
            (p8 + "80 b9 01 00 00 00 d2 e8" + cap, 0x11),  # shr al,cl=1 (flags 0x10 + ecx 1)
            (p8 + "80 b9 00 00 00 00 d2 e8" + cap, 0x06),  # shr al,cl=0 keeps flags
            (p16 + "ff 00 b9 08 00 00 00 66 d3 e0" + cap, 0x24),  # shl ax,cl=8 (0x1c + 8)
            (p16 + "00 80 b9 09 00 00 00 66 d3 f8" + cap, 0x15),  # sar ax,cl=9 (0xc + 9)
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_logic_clears_af_and_sahf_reserved(self):
        cases = [
            ("b8 10 00 00 00 bb 10 00 00 00 21 d8 9c 58 89 c7 c3", 0x202),      # and; pushfq
            ("b8 10 00 00 00 bb 10 00 00 00 21 d8 9f 0f b6 c4 89 c7 c3", 0x02),  # and; lahf
            ("b8 10 00 00 00 bb 10 00 00 00 09 d8 9c 58 89 c7 c3", 0x202),      # or; pushfq
            ("b8 10 00 00 00 bb 10 00 00 00 09 d8 9f 0f b6 c4 89 c7 c3", 0x02),
            ("b8 10 00 00 00 bb 10 00 00 00 31 d8 9c 58 89 c7 c3", 0x246),      # xor -> 0: ZF,PF
            ("b8 10 00 00 00 bb 10 00 00 00 31 d8 9f 0f b6 c4 89 c7 c3", 0x46),
            ("b8 10 00 00 00 bb 10 00 00 00 85 d8 9c 58 89 c7 c3", 0x202),      # test; pushfq
            ("b8 10 00 00 00 bb 10 00 00 00 85 d8 9f 0f b6 c4 89 c7 c3", 0x02),
            ("b8 00 08 00 00 9e 9f 0f b6 c4 89 c7 c3", 0x02),                    # sahf 0x08; lahf
            ("b8 00 20 00 00 9e 9f 0f b6 c4 89 c7 c3", 0x02),                    # sahf 0x20; lahf
            ("b8 00 ff 00 00 9e 9c 58 89 c7 c3", 0x2D7),                         # sahf 0xFF; pushfq
            ("b8 00 d5 00 00 9e 9f 0f b6 c4 89 c7 c3", 0xD7),                    # sahf 0xD5; lahf
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)

    def test_popf_masks_reserved_bits(self):
        # 0x8FF: reserved bits 1/3/5 set; popfq forces bit1, clears 3/5, OF stays
        self.assertEqual(run(asm("b8 ff 08 00 00 50 9d 9c 58 89 c7 c3"))[0], 0xAD7)

    def test_jcxz_and_loop_address_size(self):
        cases = [
            # jrcxz tests RCX; 67-prefixed jecxz tests ECX
            ("bf 00 00 00 00 48 b9 00 00 00 00 01 00 00 00 e3 05 bf 01 00 00 00 89 f8 c3", 1),
            ("bf 00 00 00 00 48 b9 00 00 00 00 01 00 00 00 67 e3 05 bf 01 00 00 00 89 f8 c3", 0),
            ("bf 00 00 00 00 48 b9 00 00 00 00 00 00 00 00 e3 05 bf 01 00 00 00 89 f8 c3", 0),
            ("bf 00 00 00 00 48 b9 00 00 00 00 00 00 00 00 67 e3 05 bf 01 00 00 00 89 f8 c3", 0),
            # loop/loopne: default counter is RCX, 67 prefix selects ECX
            ("31 c0 48 b9 02 00 00 00 01 00 00 00 ff c0 67 e2 fb 89 c7 c3", 2),
            ("31 c0 48 b9 02 00 00 00 00 00 00 00 ff c0 e2 fc 89 c7 c3", 2),
            ("31 c0 48 b9 02 00 00 00 01 00 00 00 ff c0 ff cb 67 e0 f9 89 c7 c3", 2),
        ]
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(run(asm(code))[0], expected)
        cap = _gflag_seq() + "89 cf c3"
        loope = "31 c0 48 b9 02 00 00 00 01 00 00 00 39 c0 67 e1 fb" + cap
        self.assertEqual(run(asm(loope))[0], 0x06)   # 67 loope: ECX 2 -> 0, last cmp equal


# ---------------------------------------------------------------------------
# SSE3 / SSSE3 / SSE4.1 / popcnt golden data and tests.  Every expected value
# below came from running the same instruction on a native x86-64 CPU (the
# oracle only produced numbers; the encodings and fixtures are hand-written).
# ---------------------------------------------------------------------------

_G_INPUTS = {
    'a': '00017f80ff10fe55aa33cc0ff0817e40',
    'b': '01ff0180017f02aa55cc33f00f7f80c0',
    'w': '0080ffff0080000100017fff00008000',
    'w2': 'ffff8000007f0001ff7f0002010080ff',
    'f': '0000c03f000020c00000803e00007040',
    'g': '000000bf00001040000000800000803f',
    'fn': '0000c03f0000c07f000080c0000080ff',
    'd': '000000000000f83f00000000000002c0',
    'e': '000000000000e0bf0000000000000240',
    'dn': '000000000000f87f00000000000002c0',
    'nan0': '0000c07f0000803f0000004000004040',
    'dnan0': '000000000000f87f000000000000f03f',
    'd35': '0000000000000c4000000000000002c0',
    'i4': 'fbffffff070000006079fefff0ffff7f',
    'j4': '03000000f8ffffff50c3000010000000',
    'bigf': '5ed0324f5ed032cf0000004f0000c07f',
    'bigd': '000000c00b5ae641000000c00b5ae6c1',
    'sh1': '03000000000000000000000000000000',
    'sh2': '07000000000000000000000000000000',
    'sh35': '23000000000000000000000000000000',
    'cnf': '0000c03f0000c07f000080c00000c07f',
    'cng': '0000c07f000010400000c07f000000bf',
    'cnd': '000000000000f87f000000000000f4bf',
    'cne': '000000000000e83f000000000000f87f',
    'cnfs': '0000c07f0000803f0000004000004040',
    'cngs': '0000003f0000803f0000004000004040',
    'cnfs2': '000060400000803f0000004000004040',
    'cngs2': '0000c07f0000803f0000004000004040',
    'negf': '000080c0000080bf000010c1000080be',
    'negd': '00000000000010c000000000000022c0',
}
_G_VEC = (
    ('punpcklbw', '660f60c1', 'a', 'b', '000101ff7f018080ff01107ffe0255aa'),
    ('punpcklwd', '660f61c1', 'a', 'b', '000101ff7f800180ff10017ffe5502aa'),
    ('punpckldq', '660f62c1', 'a', 'b', '00017f8001ff0180ff10fe55017f02aa'),
    ('punpcklqdq', '660f6cc1', 'a', 'b', '00017f80ff10fe5501ff0180017f02aa'),
    ('punpckhbw', '660f68c1', 'a', 'b', 'aa5533cccc330ff0f00f817f7e8040c0'),
    ('punpckhwd', '660f69c1', 'a', 'b', 'aa3355cccc0f33f0f0810f7f7e4080c0'),
    ('punpckhdq', '660f6ac1', 'a', 'b', 'aa33cc0f55cc33f0f0817e400f7f80c0'),
    ('punpckhqdq', '660f6dc1', 'a', 'b', 'aa33cc0ff0817e4055cc33f00f7f80c0'),
    ('unpcklps', '0f14c1', 'a', 'b', '00017f8001ff0180ff10fe55017f02aa'),
    ('unpckhps', '0f15c1', 'a', 'b', 'aa33cc0f55cc33f0f0817e400f7f80c0'),
    ('unpcklpd', '660f14c1', 'd', 'e', '000000000000f83f000000000000e0bf'),
    ('unpckhpd', '660f15c1', 'd', 'e', '00000000000002c00000000000000240'),
    ('packsswb', '660f63c1', 'a', 'b', '7f807f7f7f7f807f80807f8080807f80'),
    ('packssdw', '660f6bc1', 'i4', 'j4', 'fbff07000080ff7f0300f8ffff7f1000'),
    ('packuswb', '660f67c1', 'a', 'b', 'ff00ffffffff00ff0000ff000000ff00'),
    ('packusdw', '660f382bc1', 'i4', 'j4', '000007000000ffff0300000050c31000'),
    ('pmullw', '660fd5c1', 'w', 'w2', '008080ff0000000000ff00fe000000c0'),
    ('pmulhw', '660fe5c1', 'w', 'w2', '0000ffff80c001007f00feff0000ffff'),
    ('pmulhuw', '660fe4c1', 'w', 'w2', 'ff7f7f00803f01007f00fe0100007f00'),
    ('pmulld', '660f3840c1', 'i4', 'j4', 'f1ffffffc8ffffff000efad500ffffff'),
    ('pmuldq', '660f3828c1', 'i4', 'j4', 'f1ffffffffffffff000efad5feffffff'),
    ('pmuludq', '660ff4c1', 'a', 'b', '00017e03fe804040729fd6a2b9a2d20e'),
    ('pmaddwd', '660ff5c1', 'w', 'w2', '807f0000000081c000fd7e0000c0ffff'),
    ('pmulhrsw', '660f380bc1', 'w', 'w2', '01000000008102000001feff00000000'),
    ('pmaddubsw', '660f3804c1', 'a', 'b', 'ffff7fc0ef086ee5162eb4270f4e00b1'),
    ('psadbw', '660ff6c1', 'a', 'b', '3b04000000000000cd03000000000000'),
    ('phaddw', '660f3801c1', 'w', 'w2', 'ff7f00817f0080007f000080ff8181ff'),
    ('phaddd', '660f3802c1', 'i4', 'j4', '020000005079fe7ffbffffff60c30000'),
    ('phaddsw', '660f3803c1', 'w', 'w2', '008000817f0080007f00ff7fff7f81ff'),
    ('phsubw', '660f3805c1', 'w', 'w2', '0180007f810180ff7fff007eff7d8100'),
    ('phsubd', '660f3806c1', 'i4', 'j4', 'f4ffffff7079fe7f0b00000040c30000'),
    ('phsubsw', '660f3807c1', 'w', 'w2', '01800080810180ff7fff007eff7d8100'),
    ('psignb', '660f3808c1', 'a', 'b', '00ff7f80ff10feabaacdccf1f08182c0'),
    ('psignw', '660f3809c1', 'w', 'w2', '0080ffff0080000100017fff000080ff'),
    ('psignd', '660f380ac1', 'i4', 'j4', 'fbfffffff9ffffff6079fefff0ffff7f'),
    ('pabsb', '660f381cc1', 'a', 'a', '00017f80011002555633340f107f7e40'),
    ('pabsw', '660f381dc1', 'w', 'w', '00800100008000010001810000008000'),
    ('pabsd', '660f381ec1', 'i4', 'i4', '0500000007000000a0860100f0ffff7f'),
    ('pminsb', '660f3838c1', 'a', 'b', '00ff0180ff10feaaaaccccf0f08180c0'),
    ('pminsd', '660f3839c1', 'i4', 'j4', 'fbfffffff8ffffff6079feff10000000'),
    ('pminuw', '660f383ac1', 'w', 'w2', '00808000007f00010001000200008000'),
    ('pminud', '660f383bc1', 'i4', 'j4', '030000000700000050c3000010000000'),
    ('pmaxsb', '660f383cc1', 'a', 'b', '01017f80017f02555533330f0f7f7e40'),
    ('pmaxsd', '660f383dc1', 'i4', 'j4', '030000000700000050c30000f0ffff7f'),
    ('pmaxuw', '660f383ec1', 'w', 'w2', 'ffffffff00800001ff7f7fff010080ff'),
    ('pmaxud', '660f383fc1', 'i4', 'j4', 'fbfffffff8ffffff6079fefff0ffff7f'),
    ('pminsw', '660feac1', 'w', 'w2', '0080ffff0080000100017fff000080ff'),
    ('pmaxsw', '660feec1', 'w', 'w2', 'ffff8000007f0001ff7f000201008000'),
    ('pminub', '660fdac1', 'a', 'b', '00010180011002555533330f0f7f7e40'),
    ('pmaxub', '660fdec1', 'a', 'b', '01ff7f80ff7ffeaaaaccccf0f08180c0'),
    ('pshufb', '660f3800c1', 'a', 'b', '0100010001407f001000800040400000'),
    ('palignr', '660f3a0fc108', 'a', 'b', '55cc33f00f7f80c000017f80ff10fe55'),
    ('shufps', '0fc6c11b', 'a', 'b', 'f0817e40aa33cc0f017f02aa01ff0180'),
    ('shufpd', '660fc6c101', 'd', 'e', '00000000000002c0000000000000e0bf'),
    ('pshuflw', 'f20f70c11b', 'a', 'b', '02aa017f018001ff55cc33f00f7f80c0'),
    ('pshufhw', 'f30f70c1e4', 'a', 'b', '01ff0180017f02aa55cc33f00f7f80c0'),
    ('blendps', '660f3a0cc10a', 'f', 'g', '0000c03f000010400000803e0000803f'),
    ('blendpd', '660f3a0dc101', 'd', 'e', '000000000000e0bf00000000000002c0'),
    ('pblendw', '660f3a0ec1f0', 'a', 'b', '00017f80ff10fe5555cc33f00f7f80c0'),
    ('blendvps', '660f3814c1', 'a', 'b', '01ff0180ff10fe55aa33cc0ff0817e40'),
    ('blendvpd', '660f3815c1', 'd', 'e', '000000000000f83f0000000000000240'),
    ('pblendvb', '660f3810c1', 'a', 'b', '00017f80011002555533330f0f7f7e40'),
    ('insertps', '660f3a21c19d', 'a', 'b', '0000000055cc33f00000000000000000'),
    ('cmpps', '0fc2c101', 'f', 'g', '00000000ffffffff0000000000000000'),
    ('cmppd', '660fc2c103', 'd', 'e', '00000000000000000000000000000000'),
    ('cmpss', 'f30fc2c100', 'f', 'g', '00000000000020c00000803e00007040'),
    ('cmpsd', 'f20fc2c102', 'd', 'e', '000000000000000000000000000002c0'),
    ('minps', '0f5dc1', 'f', 'g', '000000bf000020c0000000800000803f'),
    ('maxps', '0f5fc1', 'fn', 'g', '0000c03f00001040000000800000803f'),
    ('minpd', '660f5dc1', 'd', 'e', '000000000000e0bf00000000000002c0'),
    ('maxpd', '660f5fc1', 'dn', 'e', '000000000000e0bf0000000000000240'),
    ('minss', 'f30f5dc1', 'f', 'g', '000000bf000020c00000803e00007040'),
    ('maxss', 'f30f5fc1', 'fn', 'g', '0000c03f0000c07f000080c0000080ff'),
    ('minsd', 'f20f5dc1', 'd', 'e', '000000000000e0bf00000000000002c0'),
    ('maxsd', 'f20f5fc1', 'dn', 'e', '000000000000e0bf00000000000002c0'),
    ('addsubps', 'f20fd0c1', 'f', 'g', '00000040000080be0000803e00009840'),
    ('addsubpd', '660fd0c1', 'd', 'e', '00000000000000400000000000000000'),
    ('haddps', 'f20f7cc1', 'f', 'g', '000080bf000080400000e03f0000803f'),
    ('haddpd', '660f7cc1', 'd', 'e', '000000000000e8bf000000000000fc3f'),
    ('hsubps', 'f20f7dc1', 'f', 'g', '00008040000060c0000030c0000080bf'),
    ('hsubpd', '660f7dc1', 'd', 'e', '0000000000000e4000000000000006c0'),
    ('movddup', 'f20f12c1', 'd', 'e', '000000000000e0bf000000000000e0bf'),
    ('movsldup', 'f30f12c1', 'f', 'g', '000000bf000000bf0000008000000080'),
    ('movshdup', 'f30f16c1', 'f', 'g', '00001040000010400000803f0000803f'),
    ('movhlps', '0f12c1', 'a', 'b', '55cc33f00f7f80c0aa33cc0ff0817e40'),
    ('movlhps', '0f16c1', 'a', 'b', '00017f80ff10fe5501ff0180017f02aa'),
    ('sqrtps', '0f51c1', 'f', 'g', '0000c0ff0000c03f000000800000803f'),
    ('sqrtps_neg', '0f51c1', 'fn', 'g', '0000c0ff0000c03f000000800000803f'),
    ('sqrtpd', '660f51c1', 'd', 'e', '000000000000f8ff000000000000f83f'),
    ('sqrtss_neg', 'f30f51c1', 'fn', 'g', '0000c0ff0000c07f000080c0000080ff'),
    ('sqrtsd_neg', 'f20f51c1', 'dn', 'e', '000000000000f8ff00000000000002c0'),
    ('cvtps2pd', '0f5ac1', 'f', 'g', '000000000000e0bf0000000000000240'),
    ('cvtpd2ps', '660f5ac1', 'd', 'e', '000000bf000010400000000000000000'),
    ('cvtdq2pd', 'f30fe6c1', 'i4', 'j4', '000000000000084000000000000020c0'),
    ('cvtdq2ps', '0f5bc1', 'i4', 'j4', '00004040000000c10050434700008041'),
    ('cvtps2dq', '660f5bc1', 'f', 'g', '00000000020000000000000001000000'),
    ('cvtps2dq_big', '660f5bc1', 'bigf', 'g', '00000000020000000000000001000000'),
    ('cvttps2dq_big', 'f30f5bc1', 'bigf', 'g', '00000000020000000000000001000000'),
    ('cvtpd2dq', 'f20fe6c1', 'd', 'e', '00000000020000000000000000000000'),
    ('cvtpd2dq_big', 'f20fe6c1', 'bigd', 'e', '00000000020000000000000000000000'),
    ('cvttpd2dq_big', '660fe6c1', 'bigd', 'e', '00000000020000000000000000000000'),
    ('cvtss2sd', 'f30f5ac1', 'f', 'g', '000000000000e0bf0000803e00007040'),
    ('cvtsd2ss', 'f20f5ac1', 'd', 'e', '000000bf0000f83f00000000000002c0'),
    ('roundps', '660f3a08c102', 'f', 'g', '0000008000004040000000800000803f'),
    ('roundpd', '660f3a09c101', 'd', 'e', '000000000000f0bf0000000000000040'),
    ('roundss', '660f3a0ac103', 'f', 'g', '00000080000020c00000803e00007040'),
    ('roundsd', '660f3a0bc10a', 'd', 'e', '000000000000008000000000000002c0'),
    ('psllw3', '660ff1c1', 'w', 'sh1', '0000f8ff000000080008f8fb00000004'),
    ('psrlw3', '660fd1c1', 'w', 'sh1', '0010ff1f001020002000ef1f00001000'),
    ('psraw3', '660fe1c1', 'w', 'sh1', '00f0ffff00f020002000efff00001000'),
    ('pslld3', '660ff2c1', 'i4', 'sh1', 'd8ffffff3800000000cbf3ff80ffffff'),
    ('psrld3', '660fd2c1', 'i4', 'sh1', 'ffffff1f000000002ccfff1ffeffff0f'),
    ('psrad3', '660fe2c1', 'i4', 'sh1', 'ffffffff000000002ccffffffeffff0f'),
    ('psllq3', '660ff3c1', 'a', 'sh1', '0008f803fc87f0af509d617e800ff403'),
    ('psrlq3', '660fd3c1', 'a', 'sh1', '20e00ff01fc2bf0a7586f9013ed00f08'),
    ('psraw7', '660fe1c1', 'w', 'sh2', '00ffffff00ff02000200feff00000100'),
    ('psrad35', '660fe2c1', 'i4', 'sh35', 'ffffffff00000000ffffffff00000000'),
    ('psrlw35', '660fd1c1', 'w', 'sh35', '00000000000000000000000000000000'),
    ('psllw35', '660ff1c1', 'w', 'sh35', '00000000000000000000000000000000'),
)
_G_MEM = (
    ('paddd/m', '660ffe4710', 'a', 'b', '0100810000900000ffffffffff00ff00'),
    ('pand/m', '660fdb4710', 'a', 'b', '00010180011002000000000000010040'),
    ('pshufb/m', '660f38004710', 'a', 'b', '0100010001407f001000800040400000'),
    ('palignr/m', '660f3a0f471003', 'a', 'b', '80017f02aa55cc33f00f7f80c000017f'),
    ('pblendw/m', '660f3a0e4710f0', 'a', 'b', '00017f80ff10fe5555cc33f00f7f80c0'),
    ('pmuldq/m', '660f38284710', 'i4', 'j4', 'f1ffffffffffffff000efad5feffffff'),
    ('pmovsxbq/m', '660f38224710', 'a', 'b', '0100000000000000ffffffffffffffff'),
    ('pmovzxbq/m', '660f38324710', 'a', 'b', '0100000000000000ff00000000000000'),
    ('blendvps/m', '660f38144710', 'a', 'b', '01ff0180ff10fe55aa33cc0ff0817e40'),
    ('insertps/m', '660f3a2147109d', 'a', 'b', '0000000001ff01800000000000000000'),
    ('roundps/m', '660f3a08471002', 'f', 'g', '0000008000004040000000800000803f'),
    ('roundsd/m', '660f3a0b47100a', 'd', 'e', '000000000000008000000000000002c0'),
    ('sqrtps/m', '0f514710', 'f', 'fn', '71c49c3f0000c07f0000c0ff0000c0ff'),
    ('sqrtss/m', 'f30f514710', 'f', 'fn', '71c49c3f000020c00000803e00007040'),
    ('sqrtsd/m', 'f20f514710', 'd', 'dn', '000000000000f87f00000000000002c0'),
    ('cvtps2pd/m', '0f5a4710', 'a', 'f', '000000000000f83f00000000000004c0'),
    ('cvtss2sd/m', 'f30f5a4710', 'f', 'g', '000000000000e0bf0000803e00007040'),
    ('cvtsd2ss/m', 'f20f5a4710', 'd', 'e', '000000bf0000f83f00000000000002c0'),
    ('addsubps/m', 'f20fd04710', 'f', 'g', '00000040000080be0000803e00009840'),
    ('psraw/m', '660fe14710', 'w', 'sh1', '00f0ffff00f020002000efff00001000'),
    ('psrad/m', '660fe24710', 'i4', 'sh1', 'ffffffff000000002ccffffffeffff0f'),
    ('pslld/m', '660ff24710', 'i4', 'sh1', 'd8ffffff3800000000cbf3ff80ffffff'),
    ('movntdqa/m', '660f382a4710', 'a', 'b', '01ff0180017f02aa55cc33f00f7f80c0'),
    ('lddqu/m', 'f20ff04710', 'a', 'b', '01ff0180017f02aa55cc33f00f7f80c0'),
)
_G_GPR = (
    ('movmskps', '0f50c0', 'a', 1),
    ('movmskpd', '660f50c0', 'a', 0),
    ('pmovmskb', '660fd7c0', 'a', 13656),
    ('pextrb', '660f3a14c803', 'a', 0),
    ('pextrw', '660fc5c005', 'a', 4044),
    ('pextrd', '660f3a16c002', 'a', 265040810),
    ('extractps', '660f3a17c001', 'a', 1442713855),
    ('movd_r', '660f7ec0', 'a', 2155806976),
    ('cvtss2si', 'f30f2dc0', 'f', 2),
    ('cvttss2si', 'f30f2cc0', 'fn', 1),
    ('cvtsd2si', 'f20f2dc0', 'd', 2),
    ('cvttsd2si_nan', 'f20f2cc0', 'dn', 2147483648),
    ('cvttss2si_big', 'f30f2cc0', 'bigf', 2147483648),
    ('cvttsd2si_big', 'f20f2cc0', 'bigd', 2147483648),
)
_G_GPR64 = (
    ('movq_r', '66480f7ec0', 'a', 3582005759),
    ('pextrq', '66480f3a16c001', 'a', 1337111130),
    ('cvtss2si64', 'f3480f2dc0', 'f', 2),
    ('cvttss2si64_nan', 'f3480f2cc0', 'fn', 1),
    ('cvtsd2si64', 'f2480f2dc0', 'd35', 4),
    ('cvttsd2si64', 'f2480f2cc0', 'd35', 3),
    ('cvtsd2si64_e', 'f2480f2dc0', 'e', 0),
)
_G_INS = (
    ('pinsrb', '660f3a20c003', 'a', 171, 2972951461),
    ('pinsrw', '660fc4c005', 'a', 2004336367, 722510757),
    ('pinsrd', '660f3a22c002', 'a', 3735928559, 1263677152),
    ('pinsrq', '66480f3a22c001', 'a', 1234605616436508552, 2445628723),
    ('movd_i', '660f6ec0', 'a', 3735928559, 3735928559),
    ('movq_i', '66480f6ec0', 'a', 1234605616436508552, 1145324748),
    ('cvtsi2ss', 'f30f2ac0', 'a', 18446744073709551611, 3672941221),
    ('cvtsi2ss64', 'f3480f2ac0', 'a', 1099511627776, 1238147749),
    ('cvtsi2sd', 'f20f2ac0', 'a', 18446744073709551611, 2410066522),
    ('cvtsi2sd64', 'f2480f2ac0', 'a', 1099511627776, 230863450),
)
_G_POPCNT = (
    ('popcnt64/0', 'f3480fb8c0', 0, 0, 2),
    ('popcnt32/0', 'f30fb8c0', 0, 0, 2),
    ('popcnt64/1', 'f3480fb8c0', 1, 1, 0),
    ('popcnt32/1', 'f30fb8c0', 1, 1, 0),
    ('popcnt64/ff', 'f3480fb8c0', 255, 8, 0),
    ('popcnt32/ff', 'f30fb8c0', 255, 8, 0),
    ('popcnt64/f0f0', 'f3480fb8c0', 61680, 8, 0),
    ('popcnt32/f0f0', 'f30fb8c0', 61680, 8, 0),
    ('popcnt64/123456789abcdef', 'f3480fb8c0', 81985529216486895, 32, 0),
    ('popcnt32/123456789abcdef', 'f30fb8c0', 81985529216486895, 20, 0),
    ('popcnt64/ffffffffffffffff', 'f3480fb8c0', 18446744073709551615, 64, 0),
    ('popcnt32/ffffffffffffffff', 'f30fb8c0', 18446744073709551615, 32, 0),
    ('popcnt/m32', 'f30fb84710', None, 11, 0),
    ('popcnt64/m', 'f3480fb84710', None, 24, 0),
)
_G_FLAGS = (
    ('comiss/lt', '0f2fc1', 'f', 'g', 0),
    ('comiss/gt', '0f2fc1', 'g', 'f', 1),
    ('comiss/eq', '0f2fc1', 'f', 'f', 2),
    ('comiss/nan', '0f2fc1', 'nan0', 'g', 7),
    ('comiss/nan7', '0f2fc1', 'g', 'nan0', 7),
    ('ucomiss/lt', '0f2ec1', 'f', 'g', 0),
    ('ucomiss/gt', '0f2ec1', 'g', 'f', 1),
    ('ucomiss/eq', '0f2ec1', 'f', 'f', 2),
    ('ucomiss/nan', '0f2ec1', 'nan0', 'g', 7),
    ('ucomiss/nan7', '0f2ec1', 'g', 'nan0', 7),
    ('comisd/lt', '660f2fc1', 'd', 'e', 0),
    ('comisd/gt', '660f2fc1', 'e', 'd', 1),
    ('comisd/eq', '660f2fc1', 'd', 'd', 2),
    ('comisd/nan', '660f2fc1', 'dnan0', 'e', 7),
    ('comisd/nan7', '660f2fc1', 'e', 'dnan0', 7),
    ('ucomisd/lt', '660f2ec1', 'd', 'e', 0),
    ('ucomisd/gt', '660f2ec1', 'e', 'd', 1),
    ('ucomisd/eq', '660f2ec1', 'd', 'd', 2),
    ('ucomisd/nan', '660f2ec1', 'dnan0', 'e', 7),
    ('ucomisd/nan7', '660f2ec1', 'e', 'dnan0', 7),
    ('ptest/ab', '660f3817c1', 'a', 'b', 0),
    ('ptest/a0', '660f3817c1', 'a', 'zero', 3),
    ('ptest/0a', '660f3817c1', 'zero', 'a', 2),
    ('ptest/00', '660f3817c1', 'zero', 'zero', 3),
    ('comiss/m', '0f2f4710', 'f', 'g', 0),
    ('ptest/m', '660f38174710', 'a', 'b', 0),
    ('ucomisd/m', '660f2f4710', 'd', 'e', 0),
)
_G_CMP = (
    ('cmpps/0/f', '0fc2c100', 'f', 'g', (0, 0, 0, 0)),
    ('cmpps/0/cnf', '0fc2c100', 'cnf', 'cng', (0, 0, 0, 0)),
    ('cmpps/1/f', '0fc2c101', 'f', 'g', (0, 4294967295, 0, 0)),
    ('cmpps/1/cnf', '0fc2c101', 'cnf', 'cng', (0, 0, 0, 0)),
    ('cmpps/2/f', '0fc2c102', 'f', 'g', (0, 4294967295, 0, 0)),
    ('cmpps/2/cnf', '0fc2c102', 'cnf', 'cng', (0, 0, 0, 0)),
    ('cmpps/3/f', '0fc2c103', 'f', 'g', (0, 0, 0, 0)),
    ('cmpps/3/cnf', '0fc2c103', 'cnf', 'cng', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/4/f', '0fc2c104', 'f', 'g', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/4/cnf', '0fc2c104', 'cnf', 'cng', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/5/f', '0fc2c105', 'f', 'g', (4294967295, 0, 4294967295, 4294967295)),
    ('cmpps/5/cnf', '0fc2c105', 'cnf', 'cng', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/6/f', '0fc2c106', 'f', 'g', (4294967295, 0, 4294967295, 4294967295)),
    ('cmpps/6/cnf', '0fc2c106', 'cnf', 'cng', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/7/f', '0fc2c107', 'f', 'g', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmpps/7/cnf', '0fc2c107', 'cnf', 'cng', (0, 0, 0, 0)),
    ('cmppd/0/d', '660fc2c100', 'd', 'e', (0, 0, 0, 0)),
    ('cmppd/0/cnd', '660fc2c100', 'cnd', 'cne', (0, 0, 0, 0)),
    ('cmppd/1/d', '660fc2c101', 'd', 'e', (0, 0, 4294967295, 4294967295)),
    ('cmppd/1/cnd', '660fc2c101', 'cnd', 'cne', (0, 0, 0, 0)),
    ('cmppd/2/d', '660fc2c102', 'd', 'e', (0, 0, 4294967295, 4294967295)),
    ('cmppd/2/cnd', '660fc2c102', 'cnd', 'cne', (0, 0, 0, 0)),
    ('cmppd/3/d', '660fc2c103', 'd', 'e', (0, 0, 0, 0)),
    ('cmppd/3/cnd', '660fc2c103', 'cnd', 'cne', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/4/d', '660fc2c104', 'd', 'e', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/4/cnd', '660fc2c104', 'cnd', 'cne', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/5/d', '660fc2c105', 'd', 'e', (4294967295, 4294967295, 0, 0)),
    ('cmppd/5/cnd', '660fc2c105', 'cnd', 'cne', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/6/d', '660fc2c106', 'd', 'e', (4294967295, 4294967295, 0, 0)),
    ('cmppd/6/cnd', '660fc2c106', 'cnd', 'cne', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/7/d', '660fc2c107', 'd', 'e', (4294967295, 4294967295, 4294967295, 4294967295)),
    ('cmppd/7/cnd', '660fc2c107', 'cnd', 'cne', (0, 0, 0, 0)),
    ('cmpss/0/f', 'f30fc2c100', 'f', 'g', (0,)),
    ('cmpss/0/cnfs', 'f30fc2c100', 'cnfs', 'cngs', (0,)),
    ('cmpss/0/cnfs2', 'f30fc2c100', 'cnfs2', 'cngs2', (0,)),
    ('cmpss/1/f', 'f30fc2c101', 'f', 'g', (0,)),
    ('cmpss/1/cnfs', 'f30fc2c101', 'cnfs', 'cngs', (0,)),
    ('cmpss/1/cnfs2', 'f30fc2c101', 'cnfs2', 'cngs2', (0,)),
    ('cmpss/2/f', 'f30fc2c102', 'f', 'g', (0,)),
    ('cmpss/2/cnfs', 'f30fc2c102', 'cnfs', 'cngs', (0,)),
    ('cmpss/2/cnfs2', 'f30fc2c102', 'cnfs2', 'cngs2', (0,)),
    ('cmpss/3/f', 'f30fc2c103', 'f', 'g', (0,)),
    ('cmpss/3/cnfs', 'f30fc2c103', 'cnfs', 'cngs', (4294967295,)),
    ('cmpss/3/cnfs2', 'f30fc2c103', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpss/4/f', 'f30fc2c104', 'f', 'g', (4294967295,)),
    ('cmpss/4/cnfs', 'f30fc2c104', 'cnfs', 'cngs', (4294967295,)),
    ('cmpss/4/cnfs2', 'f30fc2c104', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpss/5/f', 'f30fc2c105', 'f', 'g', (4294967295,)),
    ('cmpss/5/cnfs', 'f30fc2c105', 'cnfs', 'cngs', (4294967295,)),
    ('cmpss/5/cnfs2', 'f30fc2c105', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpss/6/f', 'f30fc2c106', 'f', 'g', (4294967295,)),
    ('cmpss/6/cnfs', 'f30fc2c106', 'cnfs', 'cngs', (4294967295,)),
    ('cmpss/6/cnfs2', 'f30fc2c106', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpss/7/f', 'f30fc2c107', 'f', 'g', (4294967295,)),
    ('cmpss/7/cnfs', 'f30fc2c107', 'cnfs', 'cngs', (0,)),
    ('cmpss/7/cnfs2', 'f30fc2c107', 'cnfs2', 'cngs2', (0,)),
    ('cmpsd/0/d', 'f20fc2c100', 'd', 'e', (0,)),
    ('cmpsd/0/cnfs', 'f20fc2c100', 'cnfs', 'cngs', (0,)),
    ('cmpsd/0/cnfs2', 'f20fc2c100', 'cnfs2', 'cngs2', (0,)),
    ('cmpsd/1/d', 'f20fc2c101', 'd', 'e', (0,)),
    ('cmpsd/1/cnfs', 'f20fc2c101', 'cnfs', 'cngs', (0,)),
    ('cmpsd/1/cnfs2', 'f20fc2c101', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpsd/2/d', 'f20fc2c102', 'd', 'e', (0,)),
    ('cmpsd/2/cnfs', 'f20fc2c102', 'cnfs', 'cngs', (0,)),
    ('cmpsd/2/cnfs2', 'f20fc2c102', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpsd/3/d', 'f20fc2c103', 'd', 'e', (0,)),
    ('cmpsd/3/cnfs', 'f20fc2c103', 'cnfs', 'cngs', (0,)),
    ('cmpsd/3/cnfs2', 'f20fc2c103', 'cnfs2', 'cngs2', (0,)),
    ('cmpsd/4/d', 'f20fc2c104', 'd', 'e', (4294967295,)),
    ('cmpsd/4/cnfs', 'f20fc2c104', 'cnfs', 'cngs', (4294967295,)),
    ('cmpsd/4/cnfs2', 'f20fc2c104', 'cnfs2', 'cngs2', (4294967295,)),
    ('cmpsd/5/d', 'f20fc2c105', 'd', 'e', (4294967295,)),
    ('cmpsd/5/cnfs', 'f20fc2c105', 'cnfs', 'cngs', (4294967295,)),
    ('cmpsd/5/cnfs2', 'f20fc2c105', 'cnfs2', 'cngs2', (0,)),
    ('cmpsd/6/d', 'f20fc2c106', 'd', 'e', (4294967295,)),
    ('cmpsd/6/cnfs', 'f20fc2c106', 'cnfs', 'cngs', (4294967295,)),
    ('cmpsd/6/cnfs2', 'f20fc2c106', 'cnfs2', 'cngs2', (0,)),
    ('cmpsd/7/d', 'f20fc2c107', 'd', 'e', (4294967295,)),
    ('cmpsd/7/cnfs', 'f20fc2c107', 'cnfs', 'cngs', (4294967295,)),
    ('cmpsd/7/cnfs2', 'f20fc2c107', 'cnfs2', 'cngs2', (4294967295,)),
)
_G_LANE = (
    ('cvtps2pd', '0f5ac1', 'f', 'g', (0, 3219128320, 0, 1073872896)),
    ('cvtps2pd/m', '0f5a4710', 'f', 'g', (0, 3219128320, 0, 1073872896)),
    ('sqrtps_allneg', '0f51c1', 'negf', 'g', (4290772992, 1069547520, 2147483648, 1065353216)),
    ('sqrtpd_allneg', '660f51c1', 'negd', 'e', (0, 4294443008, 0, 1073217536)),
    ('pshufb', '660f3800c1', 'a', 'b', (65537, 8339457, 8388624, 16448)),
    ('pshuflw', 'f20f70c11b', 'a', 'b', (2130815490, 4278288385, 4029926485, 3229646607)),
    ('cvtpd2dq_big', 'f20fe6c1', 'bigd', 'e', (0, 2, 0, 0)),
    ('cvtps2dq_big', '660f5bc1', 'bigf', 'g', (0, 2, 0, 1)),
)
_G_BLEND = (
    ('blendvps/xmm1', '660f3814c8', '00017f80ff10fe55aa33cc0ff0817e40', '01ff0180017f02aa55cc33f00f7f80c0', '00017f80017f02aa55cc33f00f7f80c0'),
    ('blendvpd/xmm1', '660f3815c8', '000000000000f83f00000000000002c0', '000000000000e0bf0000000000000240', '000000000000e0bf00000000000002c0'),
    ('pblendvb/xmm1', '660f3810c8', '00017f80ff10fe55aa33cc0ff0817e40', '01ff0180017f02aa55cc33f00f7f80c0', '01ff0180ff7ffeaaaaccccf0f08180c0'),
)

_SIMD_SAMPLES = (
    ('660f58c1', 'addpd'),
    ('0f58c1', 'addps'),
    ('f20f58c1', 'addsd'),
    ('f30f58c1', 'addss'),
    ('660fd0c1', 'addsubpd'),
    ('f20fd0c1', 'addsubps'),
    ('660f55c1', 'andnpd'),
    ('0f55c1', 'andnps'),
    ('660f54c1', 'andpd'),
    ('0f54c1', 'andps'),
    ('660f3a0dc101', 'blendpd'),
    ('660f3a0cc105', 'blendps'),
    ('660f3815c1', 'blendvpd'),
    ('660f3814c1', 'blendvps'),
    ('660fc2c11b', 'cmppd'),
    ('0fc2c11b', 'cmpps'),
    ('f20fc2c11b', 'cmpsd'),
    ('f30fc2c11b', 'cmpss'),
    ('660f2fc1', 'comisd'),
    ('0f2fc1', 'comiss'),
    ('f30fe6c1', 'cvtdq2pd'),
    ('0f5bc1', 'cvtdq2ps'),
    ('f20fe6c1', 'cvtpd2dq'),
    ('660f5ac1', 'cvtpd2ps'),
    ('660f5bc1', 'cvtps2dq'),
    ('0f5ac1', 'cvtps2pd'),
    ('f20f2dc1', 'cvtsd2si'),
    ('f20f5ac1', 'cvtsd2ss'),
    ('f20f2ac1', 'cvtsi2sd'),
    ('f30f2ac1', 'cvtsi2ss'),
    ('f30f5ac1', 'cvtss2sd'),
    ('f30f2dc1', 'cvtss2si'),
    ('660fe6c1', 'cvttpd2dq'),
    ('f30f5bc1', 'cvttps2dq'),
    ('f20f2cc1', 'cvttsd2si'),
    ('f30f2cc1', 'cvttss2si'),
    ('660f5ec1', 'divpd'),
    ('0f5ec1', 'divps'),
    ('f20f5ec1', 'divsd'),
    ('f30f5ec1', 'divss'),
    ('660f3a41c133', 'dppd'),
    ('660f3a40c1ff', 'dpps'),
    ('660f3a17c001', 'extractps'),
    ('660f7cc1', 'haddpd'),
    ('f20f7cc1', 'haddps'),
    ('660f7dc1', 'hsubpd'),
    ('f20f7dc1', 'hsubps'),
    ('660f3a21c110', 'insertps'),
    ('f20ff04710', 'lddqu'),
    ('660f5fc1', 'maxpd'),
    ('0f5fc1', 'maxps'),
    ('f20f5fc1', 'maxsd'),
    ('f30f5fc1', 'maxss'),
    ('660f5dc1', 'minpd'),
    ('0f5dc1', 'minps'),
    ('f20f5dc1', 'minsd'),
    ('f30f5dc1', 'minss'),
    ('660f28c1', 'movapd'),
    ('0f28c1', 'movaps'),
    ('660f6ec1', 'movd'),
    ('f20f12c1', 'movddup'),
    ('660f6fc1', 'movdqa'),
    ('f30f6fc1', 'movdqu'),
    ('0f12c1', 'movhlps'),
    ('660f164710', 'movhpd'),
    ('0f164710', 'movhps'),
    ('0f16c1', 'movlhps'),
    ('660f124710', 'movlpd'),
    ('0f124710', 'movlps'),
    ('660f50c0', 'movmskpd'),
    ('0f50c0', 'movmskps'),
    ('660fe74740', 'movntdq'),
    ('660f382a4710', 'movntdqa'),
    ('660f2b4740', 'movntpd'),
    ('0f2b4740', 'movntps'),
    ('f30f7ec1', 'movq'),
    ('f20f10c1', 'movsd'),
    ('f30f16c1', 'movshdup'),
    ('f30f12c1', 'movsldup'),
    ('f30f10c1', 'movss'),
    ('660f10c1', 'movupd'),
    ('0f10c1', 'movups'),
    ('660f3a42c100', 'mpsadbw'),
    ('660f59c1', 'mulpd'),
    ('0f59c1', 'mulps'),
    ('f20f59c1', 'mulsd'),
    ('f30f59c1', 'mulss'),
    ('660f56c1', 'orpd'),
    ('0f56c1', 'orps'),
    ('660f381cc1', 'pabsb'),
    ('660f381ec1', 'pabsd'),
    ('660f381dc1', 'pabsw'),
    ('660f6bc1', 'packssdw'),
    ('660f63c1', 'packsswb'),
    ('660f382bc1', 'packusdw'),
    ('660f67c1', 'packuswb'),
    ('660ffcc1', 'paddb'),
    ('660ffec1', 'paddd'),
    ('660fd4c1', 'paddq'),
    ('660fecc1', 'paddsb'),
    ('660fedc1', 'paddsw'),
    ('660fdcc1', 'paddusb'),
    ('660fddc1', 'paddusw'),
    ('660ffdc1', 'paddw'),
    ('660f3a0fc108', 'palignr'),
    ('660fdbc1', 'pand'),
    ('660fdfc1', 'pandn'),
    ('660fe0c1', 'pavgb'),
    ('660fe3c1', 'pavgw'),
    ('660f3810c1', 'pblendvb'),
    ('660f3a0ec105', 'pblendw'),
    ('660f74c1', 'pcmpeqb'),
    ('660f76c1', 'pcmpeqd'),
    ('660f3829c1', 'pcmpeqq'),
    ('660f75c1', 'pcmpeqw'),
    ('660f64c1', 'pcmpgtb'),
    ('660f66c1', 'pcmpgtd'),
    ('660f3837c1', 'pcmpgtq'),
    ('660f65c1', 'pcmpgtw'),
    ('660f3a14c001', 'pextrb'),
    ('660f3a16c001', 'pextrd'),
    ('660f3a15c001', 'pextrw'),
    ('660f3802c1', 'phaddd'),
    ('660f3803c1', 'phaddsw'),
    ('660f3801c1', 'phaddw'),
    ('660f3806c1', 'phsubd'),
    ('660f3807c1', 'phsubsw'),
    ('660f3805c1', 'phsubw'),
    ('660f3841c1', 'phminposuw'),
    ('660f3a20c001', 'pinsrb'),
    ('660f3a22c001', 'pinsrd'),
    ('660fc4c001', 'pinsrw'),
    ('660f3804c1', 'pmaddubsw'),
    ('660ff5c1', 'pmaddwd'),
    ('660f383cc1', 'pmaxsb'),
    ('660f383dc1', 'pmaxsd'),
    ('660feec1', 'pmaxsw'),
    ('660fdec1', 'pmaxub'),
    ('660f383fc1', 'pmaxud'),
    ('660f383ec1', 'pmaxuw'),
    ('660f3838c1', 'pminsb'),
    ('660f3839c1', 'pminsd'),
    ('660feac1', 'pminsw'),
    ('660fdac1', 'pminub'),
    ('660f383bc1', 'pminud'),
    ('660f383ac1', 'pminuw'),
    ('660fd7c0', 'pmovmskb'),
    ('660f3821c1', 'pmovsxbd'),
    ('660f3822c1', 'pmovsxbq'),
    ('660f3820c1', 'pmovsxbw'),
    ('660f3825c1', 'pmovsxdq'),
    ('660f3823c1', 'pmovsxwd'),
    ('660f3824c1', 'pmovsxwq'),
    ('660f3831c1', 'pmovzxbd'),
    ('660f3832c1', 'pmovzxbq'),
    ('660f3830c1', 'pmovzxbw'),
    ('660f3835c1', 'pmovzxdq'),
    ('660f3833c1', 'pmovzxwd'),
    ('660f3834c1', 'pmovzxwq'),
    ('660f3828c1', 'pmuldq'),
    ('660f380bc1', 'pmulhrsw'),
    ('660fe4c1', 'pmulhuw'),
    ('660fe5c1', 'pmulhw'),
    ('660f3840c1', 'pmulld'),
    ('660fd5c1', 'pmullw'),
    ('660ff4c1', 'pmuludq'),
    ('660febc1', 'por'),
    ('660ff6c1', 'psadbw'),
    ('660f3800c1', 'pshufb'),
    ('660f70c11b', 'pshufd'),
    ('f30f70c11b', 'pshufhw'),
    ('f20f70c11b', 'pshuflw'),
    ('660f3808c1', 'psignb'),
    ('660f380ac1', 'psignd'),
    ('660f3809c1', 'psignw'),
    ('660f72f001', 'pslld'),
    ('660f73f801', 'pslldq'),
    ('660f73f001', 'psllq'),
    ('660f71f001', 'psllw'),
    ('660f72e001', 'psrad'),
    ('660f71e001', 'psraw'),
    ('660f72d001', 'psrld'),
    ('660f73d801', 'psrldq'),
    ('660f73d001', 'psrlq'),
    ('660f71d001', 'psrlw'),
    ('660ff8c1', 'psubb'),
    ('660ffac1', 'psubd'),
    ('660ffbc1', 'psubq'),
    ('660fe8c1', 'psubsb'),
    ('660fe9c1', 'psubsw'),
    ('660fd8c1', 'psubusb'),
    ('660fd9c1', 'psubusw'),
    ('660ff9c1', 'psubw'),
    ('660f3817c1', 'ptest'),
    ('660f68c1', 'punpckhbw'),
    ('660f6ac1', 'punpckhdq'),
    ('660f6dc1', 'punpckhqdq'),
    ('660f69c1', 'punpckhwd'),
    ('660f60c1', 'punpcklbw'),
    ('660f62c1', 'punpckldq'),
    ('660f6cc1', 'punpcklqdq'),
    ('660f61c1', 'punpcklwd'),
    ('660fefc1', 'pxor'),
    ('660f3a09c103', 'roundpd'),
    ('660f3a08c103', 'roundps'),
    ('660f3a0bc103', 'roundsd'),
    ('660f3a0ac103', 'roundss'),
    ('660fc6c11b', 'shufpd'),
    ('0fc6c11b', 'shufps'),
    ('660f51c1', 'sqrtpd'),
    ('0f51c1', 'sqrtps'),
    ('f20f51c1', 'sqrtsd'),
    ('f30f51c1', 'sqrtss'),
    ('660f5cc1', 'subpd'),
    ('0f5cc1', 'subps'),
    ('f20f5cc1', 'subsd'),
    ('f30f5cc1', 'subss'),
    ('660f2ec1', 'ucomisd'),
    ('0f2ec1', 'ucomiss'),
    ('660f15c1', 'unpckhpd'),
    ('0f15c1', 'unpckhps'),
    ('660f14c1', 'unpcklpd'),
    ('0f14c1', 'unpcklps'),
    ('660ff2c1', 'pslld'),
    ('660ff3c1', 'psllq'),
    ('660ff1c1', 'psllw'),
    ('660fe2c1', 'psrad'),
    ('660fe1c1', 'psraw'),
    ('660fd2c1', 'psrld'),
    ('660fd3c1', 'psrlq'),
    ('660fd1c1', 'psrlw'),
    ('660f57c1', 'xorpd'),
    ('0f57c1', 'xorps'),
)


def _gflag_seq():
    """Capture CF, ZF, PF, SF, OF into ecx as bits 0..4 (clobbers eax/ecx only)."""
    out = ""
    for op, weight in ((0x92, 1), (0x94, 2), (0x9A, 4), (0x98, 8), (0x90, 16)):
        out += f"0f{op:02x}c0" + "0fb6c0" + "8d0400" * (weight.bit_length() - 1) + "8d0c01"
    return out


@unittest.skipUnless(HAS_RUNNER, "needs qemu-system-aarch64 or the unicorn package")
class ExecSseExtTests(unittest.TestCase):
    """SSE3 / SSSE3 / SSE4.1 / popcnt execution against the x86-64 oracle golden data."""

    def test_vec_reg_golden(self):
        for name, ophex, ak, bk, out in _G_VEC:
            with self.subTest(op=name):
                code = (_vec_setup(bytes.fromhex(_G_INPUTS[ak]), bytes.fromhex(_G_INPUTS[bk]))
                        + _load_vec(0, 0) + _load_vec(1, 16) + ophex + _FOLD_OUT)
                self.assertEqual(run(asm(code))[0], _fold128(bytes.fromhex(out)))

    def test_vec_mem_golden(self):
        for name, ophex, ak, bk, out in _G_MEM:
            with self.subTest(op=name):
                code = (_vec_setup(bytes.fromhex(_G_INPUTS[ak]), bytes.fromhex(_G_INPUTS[bk]))
                        + _load_vec(0, 0) + ophex + _FOLD_OUT)
                self.assertEqual(run(asm(code))[0], _fold128(bytes.fromhex(out)))

    def test_gpr_transfers_golden(self):
        for name, ophex, ak, exp in _G_GPR:
            with self.subTest(op=name):
                code = (_vec_setup(bytes.fromhex(_G_INPUTS[ak]), bytes(16))
                        + _load_vec(0, 0) + _load_vec(1, 16) + ophex + "89 c7 c3")
                self.assertEqual(run(asm(code))[0], exp)
        for name, ophex, ak, exp in _G_GPR64:
            with self.subTest(op=name):
                code = (_vec_setup(bytes.fromhex(_G_INPUTS[ak]), bytes(16))
                        + _load_vec(0, 0) + _load_vec(1, 16) + ophex
                        + "48 89 47 30" + "8b 4f 30" + "33 4f 34" + "89 cf c3")
                self.assertEqual(run(asm(code))[0], exp)

    def test_gpr_to_xmm_golden(self):
        for name, ophex, ak, val, fold in _G_INS:
            with self.subTest(op=name):
                a = bytes.fromhex(_G_INPUTS[ak])
                code = (_vec_setup(a, bytes(16)) + _load_vec(0, 0) + _load_vec(1, 16)
                        + _qword_store(0x30, val) + "48 8b 47 30" + ophex + _FOLD_OUT)
                self.assertEqual(run(asm(code))[0], fold)

    def test_popcnt_golden(self):
        cap = _gflag_seq()
        for name, ophex, val, fold, flg in _G_POPCNT:
            with self.subTest(op=name):
                if val is None:                     # memory source at [rdi+0x10]
                    code = (_vec_setup(bytes(16), bytes.fromhex(_G_INPUTS["b"])) + "31 c9" + ophex)
                else:                               # register source loaded from scratch
                    code = (_vec_setup(bytes(16), bytes(16)) + "31 c9"
                            + _qword_store(0x30, val) + "48 8b 47 30" + ophex)
                code += ("48 89 47 30" + cap + "8b 47 30" + "33 47 34" + "31 c8" + "89 c7" + "c3")
                self.assertEqual(run(asm(code))[0], fold ^ flg)

    def test_flag_ops_golden(self):
        cap = _gflag_seq()
        for name, ophex, ak, bk, exp in _G_FLAGS:
            with self.subTest(op=name):
                a = bytes(16) if ak == "zero" else bytes.fromhex(_G_INPUTS[ak])
                b = bytes(16) if bk == "zero" else bytes.fromhex(_G_INPUTS[bk])
                code = (_vec_setup(a, b) + "31 c9" + _load_vec(0, 0) + _load_vec(1, 16)
                        + ophex + cap + "89 cf c3")
                self.assertEqual(run(asm(code))[0], exp)


    def test_fp_cmp_predicates_lane_wise(self):
        # all eight cmpps/cmppd/cmpss/cmpsd predicates, lane by lane, numeric and NaN mixes
        for name, ophex, ak, bk, lanes in _G_CMP:
            a = bytes.fromhex(_G_INPUTS[ak])
            b = bytes.fromhex(_G_INPUTS[bk])
            for lane, exp in enumerate(lanes):
                with self.subTest(op=name, lane=lane):
                    code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + ophex
                            + f"66 0f 3a 16 c0 {lane:02x}" + "89 c7 c3")  # pextrd eax,xmm0,lane
                    self.assertEqual(run(asm(code))[0], exp)

    def test_lane_wise_results(self):
        # checks every 32-bit lane, so results with identical lanes (e.g. all-indefinite
        # sqrtsd) cannot hide behind an XOR fold
        for name, ophex, ak, bk, lanes in _G_LANE:
            a = bytes.fromhex(_G_INPUTS[ak])
            b = bytes.fromhex(_G_INPUTS[bk])
            for lane, exp in enumerate(lanes):
                with self.subTest(op=name, lane=lane):
                    code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + ophex
                            + f"66 0f 3a 16 c0 {lane:02x}" + "89 c7 c3")
                    self.assertEqual(run(asm(code))[0], exp)

    def test_blend_mask_comes_from_xmm0(self):
        # dst is xmm1, the implicit mask and source are xmm0: lane = mask MSB ? xmm0 : xmm1
        for name, ophex, ah, bh, out in _G_BLEND:
            with self.subTest(op=name):
                a = bytes.fromhex(ah)
                b = bytes.fromhex(bh)
                code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + ophex
                        + _store_vec(1, 0x20) + _FOLD_MEM)
                self.assertEqual(run(asm(code))[0], _fold128(bytes.fromhex(out)))

    def test_dp_mpsadbw_phminposuw_golden(self):
        # hand-computed values, not oracle output: each result dword is read back with
        # pextrd, so equal lanes cannot hide behind an XOR fold and NaN/Inf placed in a
        # masked-off dpps/dppd lane would show if it leaked into the sum
        z16 = "00" * 16
        f1234 = "0000803f000000400000404000008040"       # 1.0 2.0 3.0 4.0
        f5678 = "0000a0400000c0400000e04000000041"       # 5.0 6.0 7.0 8.0
        d15_20 = "000000000000f83f0000000000000040"      # 1.5 2.0 (double)
        d40_80 = "00000000000010400000000000002040"      # 4.0 8.0 (double)
        b1_16 = "0102030405060708090a0b0c0d0e0f10"       # bytes 1..16
        mpsrc = "010203040a0a0a0a" + "00" * 8            # 1,2,3,4,10,10,10,10,0...
        phsrc = "11000500090003000700020008000400"       # words 0x11 5 9 3 7 2 8 4 (min 2 at index 5)
        cases = (
            # phminposuw reads only the source; dst holds zeros, not a zero word to win with
            ("phminposuw", "660f3841c1", z16, phsrc, (0x00050002, 0, 0, 0)),
            ("phminposuw/ties", "660f3841c1", z16,
             "0500010001000900ffff0100ffffffff", (0x00010001, 0, 0, 0)),
            ("phminposuw/unsigned", "660f3841c1", z16,
             "0080ffff050001800280feffff7ffdff", (0x00020005, 0, 0, 0)),
            ("phminposuw/first", "660f3841c1", z16,
             "01000200030004000500060007000800", (0x00000001, 0, 0, 0)),
            ("phminposuw/self", "660f3841c0", phsrc, b1_16, (0x00050002, 0, 0, 0)),
            # dpps: imm8[7:4] picks the products, imm8[3:0] the result lanes
            ("dpps/ff", "660f3a40c1ff", f1234, f5678, (0x428C0000,) * 4),
            ("dpps/1f", "660f3a40c11f", f1234, f5678, (0x40A00000,) * 4),
            ("dpps/f2", "660f3a40c1f2", f1234, f5678, (0, 0x428C0000, 0, 0)),
            ("dpps/2a-inf-masked", "660f3a40c12a", "0000803f000000400000807f00008040", f5678,
             (0, 0x41400000, 0, 0x41400000)),
            ("dpps/0f-no-products", "660f3a40c10f", f1234, f5678, (0, 0, 0, 0)),
            ("dpps/f0-no-lanes", "660f3a40c1f0", f1234, f5678, (0, 0, 0, 0)),
            # dppd: imm8[5:4] picks the products, imm8[1:0] the result lanes
            ("dppd/33", "660f3a41c133", d15_20, d40_80, (0, 0x40360000, 0, 0x40360000)),
            ("dppd/21-inf-masked", "660f3a41c121",
             "000000000000f07f0000000000000040", d40_80, (0, 0x40300000, 0, 0)),
            ("dppd/12", "660f3a41c112", d15_20, d40_80, (0, 0, 0, 0x40180000)),
            # mpsadbw: 8 sliding 4-byte SADs; imm8[1:0] src offset, imm8[2] dst start (0/4)
            ("mpsadbw/00", "660f3a42c100", b1_16, mpsrc,
             (0x00040000, 0x000C0008, 0x00140010, 0x001C0018)),
            ("mpsadbw/02", "660f3a42c102", b1_16, mpsrc,
             (0x000D0011, 0x00090009, 0x00090009, 0x000B0009)),
            ("mpsadbw/04", "660f3a42c104", b1_16, mpsrc,
             (0x00140010, 0x001C0018, 0x00240020, 0x002C0028)),
            ("mpsadbw/0c", "660f3a42c10c", b1_16, mpsrc,
             (0x00140010, 0x001C0018, 0x00240020, 0x002C0028)),
            ("mpsadbw/07", "660f3a42c107", b1_16, mpsrc,
             (0x0008000A, 0x00060006, 0x000C0008, 0x00140010)),
            ("mpsadbw/self", "660f3a42c000", b1_16, mpsrc,
             (0x00040000, 0x000C0008, 0x00140010, 0x001C0018)),
        )
        for name, ophex, ah, bh, lanes in cases:
            a, b = bytes.fromhex(ah), bytes.fromhex(bh)
            for lane, exp in enumerate(lanes):
                with self.subTest(op=name, lane=lane):
                    code = (_vec_setup(a, b) + _load_vec(0, 0) + _load_vec(1, 16) + ophex
                            + f"66 0f 3a 16 c0 {lane:02x}" + "89 c7 c3")  # pextrd eax,xmm0,lane
                    self.assertEqual(run(asm(code))[0], exp)
        # memory-source forms: the second operand is the m128 at [rdi+0x10]
        for name, ophex, ah, bh, exp in (
            ("dpps/m128", "660f3a4047101f", f1234, f5678, 0x40A00000),
            ("mpsadbw/m128", "660f3a42471004", b1_16, mpsrc, 0x00140010),
            ("phminposuw/m128", "660f38414710", z16, phsrc, 0x00050002),
        ):
            with self.subTest(op=name):
                code = (_vec_setup(bytes.fromhex(ah), bytes.fromhex(bh)) + _load_vec(0, 0)
                        + ophex + "66 0f 3a 16 c0 00" + "89 c7 c3")
                self.assertEqual(run(asm(code))[0], exp)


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
        # pcmpestri, pcmpistrm, crc32 and no-prefix MMX movd/movq are outside the subset:
        # generic hazards, no crash
        for hx in ("66 0f 3a 61 c1 00", "66 0f 3a 63 c1 00", "f2 0f 38 f1 c1",
                   "0f 6e c0", "0f 7e c0"):
            with self.subTest(hx=hx):
                tr = x.translate_function(asm(hx), GUEST_VA)
                self.assertEqual(tr.stats["insns"], 0)
                self.assertEqual(len(tr.stats["unhandled"]), 1)
                self.assertIn("simd", tr.stats["unhandled"][0])

    def test_every_simd_mnemonic_decodes_and_translates(self):
        # one encoding for each of the 225 SIMD mnemonics in SIMD_LEGACY_MNEMONICS
        seen = set()
        for hx, mn in _SIMD_SAMPLES:
            with self.subTest(mn=mn, hx=hx):
                raw = asm(hx)
                ins = x.decode_one(raw, 0, len(raw), 0x1000)
                self.assertEqual((ins.mnem, ins.kind), (mn, "simd"), hx)
                self.assertEqual(ins.size, len(raw), hx)
                self.one(hx)
                seen.add(mn)
        self.assertEqual(seen, set(x.SIMD_LEGACY_MNEMONICS))
        self.assertEqual(len(seen), 225)

    def test_popcnt_translates(self):
        for hx in ("f3 0f b8 c0", "f3 48 0f b8 c1", "f3 0f b8 47 10", "f3 4c 0f b8 47 10"):
            with self.subTest(hx=hx):
                ins = x.decode_one(asm(hx), 0, len(asm(hx)), 0x1000)
                self.assertEqual((ins.mnem, ins.kind), ("popcnt", "alu"), hx)
                self.one(hx)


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
        code = asm("66 0f 3a 61 c1 00 c3")          # pcmpestri (outside the subset); ret
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", code)
            dst = os.path.join(d, "kernel.bin")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = x.main(["--emit-kernel", src, "--out", dst])
            self.assertEqual(rc, 1)
            self.assertIn("unhandled", out.getvalue() + err.getvalue())
            self.assertTrue(os.path.exists(dst))

    @unittest.skipUnless(HAS_RUNNER, "needs qemu-system-aarch64 or the unicorn package")
    def test_run_prints_result(self):
        code = asm("b8 78 56 34 12 66 0f 6e c0 66 0f 7e c7 c3")
        with tempfile.TemporaryDirectory() as d:
            src = self._write(d, "f.bin", code)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = x.main(["--run", src])
        self.assertEqual(rc, 0)
        self.assertIn("R=12345678", out.getvalue())

    def test_version(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                x.main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), f"vice-recomp {x.VERSION}")


if __name__ == "__main__":
    unittest.main()
