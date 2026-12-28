#!/usr/bin/env python3
"""Tests of the intermediate representation and its output for A2: ir.py BUILD CHAIN [SEED]

Every operation with every type, with values computed here, and the programs in ir/. Each one is translated by the
compiler from the chain and by the one from gfortran, which have to write the same. Node runs the modules."""
import glob
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

BUILD, CHAIN = map(os.path.abspath, sys.argv[1:3])
HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = f"{CHAIN}/../../chain/webassembly/run.js"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else random.randrange(10**6)
random.seed(SEED)
WORK = tempfile.TemporaryDirectory()
with open(f"{HERE}/../src/program_start.a2", "rb") as file:
    START = file.read()

BITS = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "u8": 8, "u16": 16, "u32": 32, "u64": 64}
INTEGERS, REALS = list(BITS), ["f32", "f64"]


def run(program, text):
    done = subprocess.run([f"{CHAIN}/starter", program], input=text, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    return done.returncode, done.stdout, done.stderr


def translate(name, translator, text):
    status, output, message = run(f"{BUILD}/{translator}", text.encode())
    host = subprocess.run([f"{BUILD}/host-{translator}"], input=text.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if status or host.returncode or output != host.stdout:
        sys.exit(f"{name}: not translated, or not the same by the chain and by gfortran\n{message.decode()}{host.stderr.decode()}")
    return output


def execute(name, text):
    """Runs as machine code and as WebAssembly module, with the same output"""
    status, code, message = run(f"{CHAIN}/a2", START + translate(name, "ir_to_a2", text))
    if status:
        sys.exit(f"{name}: A2 rejects {message.decode()}")
    program = f"{WORK.name}/{name}"
    with open(program, "wb") as file:
        file.write(code)
    with open(f"{program}.wasm", "wb") as file:
        file.write(translate(name, "ir_to_module", text))
    done = run(program, b"")
    module = subprocess.run(["node", MODULES, f"{program}.wasm"], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    if (module.returncode, module.stdout, module.stderr) != done:
        sys.exit(f"{name}, seed {SEED}: as module status {module.returncode}, output {module.stdout[:200]} {module.stderr.decode()[-2000:]}\n"
                 f"as machine code {done[0]}, {done[1][:200]}")
    return done


def wrap(type_, n):
    n &= (1 << BITS[type_]) - 1
    return n - (1 << BITS[type_]) if type_[0] == "i" and n >> (BITS[type_] - 1) else n


def single(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def bits(type_, x):          # as the constant in the text
    if type_ == "f64":
        return struct.unpack("q", struct.pack("d", x))[0]
    if type_ == "f32":
        return struct.unpack("I", struct.pack("f", x))[0]
    return x - (1 << 64) if x >> 63 == 1 else x


def some(type_):
    if type_ in REALS:
        x = random.choice([0.0, 1.0, -1.5, 3.0e9, random.uniform(-100, 100), random.uniform(-1e6, 1e6)])
        return single(x) if type_ == "f32" else x
    n = random.choice([0, 1, 2, 7, -1, -2, 1 << (BITS[type_] - 1), (1 << (BITS[type_] - 1)) - 1, random.getrandbits(64), random.getrandbits(5)])
    return wrap(type_, n)


def quotient(a, b):
    return abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)


def expected(operation, type_, a, b):
    comparisons = {"equal": a == b, "not_equal": a != b, "less": a < b, "less_equal": a <= b, "greater": a > b, "greater_equal": a >= b}
    if operation in comparisons:
        return "i32", int(comparisons[operation])
    if type_ in REALS:
        r = {"add": a + b, "subtract": a - b, "multiply": a * b, "divide": a / b if b else 0.0}[operation]
        return type_, single(r) if type_ == "f32" else r
    r = {"add": lambda: a + b, "subtract": lambda: a - b, "multiply": lambda: a * b, "divide": lambda: quotient(a, b),
         "remainder": lambda: a - quotient(a, b) * b, "and": lambda: a & b, "or": lambda: a | b, "xor": lambda: a ^ b,
         "shift_left": lambda: a << b, "shift_right": lambda: a >> b}[operation]()
    return type_, wrap(type_, r)


class Program:
    def __init__(self):
        self.code, self.data, self.checks = [], [], 0

    def value(self, type_, x, place=None):
        way = random.randrange(3) if place is None else place
        if way == 0:
            self.code.append(f"constant {type_} {bits(type_, x)}")
        elif way == 1:
            name = f"v{len(self.data)}"
            self.data.append(f"data {name} {int(type_[1:]) // 8}\nconstant u8 1\nend_data\ndata {name}x 1\nzeros 3\nconstant {type_} {bits(type_, x)}\nend_data")
            self.code.append(f"address {name}x 3\nload {type_}")
        else:
            offset = random.randrange(0, 1000)
            self.code.append(f"local {offset}\nconstant {type_} {bits(type_, x)}\nstore {type_}\nlocal {offset}\nload {type_}")

    def check(self, type_, x):       # the value on top is x
        self.checks += 1
        self.code.append(f"constant {type_} {bits(type_, x)}\n{'equal ' + type_}\nconstant i32 0\nequal i32\nif\n"
                         f"constant i32 {self.checks}\ncall failed 1\nend")

    def text(self):
        return "\n".join(self.data) + "\n" + PRINT + "procedure start 1016\n" + "\n".join(self.code) + "\nend_procedure\n"


PRINT = """procedure failed 0
parameter 0
load i32
call print_number 1
constant i32 10
call write_byte 1
end_procedure
procedure print_number 0
parameter 0
load i64
constant i64 9
greater i64
if
parameter 0
load i64
constant i64 10
divide i64
call print_number 1
end
parameter 0
load i64
constant i64 10
remainder i64
constant i32 48
add i32
call write_byte 1
end_procedure
"""


def operations():
    p = Program()
    what = [None]
    def done(text):
        while len(what) <= p.checks:
            what.append(text)
    for _ in range(4):
        for operation in "add subtract multiply divide remainder and or xor shift_left shift_right equal not_equal less less_equal greater greater_equal".split():
            for type_ in INTEGERS + REALS:
                if type_ in REALS and operation in ("remainder", "and", "or", "xor", "shift_left", "shift_right"):
                    continue
                a, b = some(type_), some(type_)
                # the smallest number divided by -1 does not fit, WebAssembly stops
                if operation in ("divide", "remainder") and type_ in INTEGERS and (b == 0 or (b == -1 and a == -(1 << (BITS[type_] - 1)))):
                    b = 1
                if operation == "divide" and type_ in REALS and b == 0:
                    b = 1.0
                if operation.startswith("shift"):
                    b = random.randrange(BITS[type_])
                if random.random() < 0.2 and not operation.startswith("shift") and (a or operation not in ("divide", "remainder")):
                    b = a
                    if operation in ("divide", "remainder") and a == 0: b = 1
                p.value(type_, a)
                p.value(type_, b)
                p.code.append(f"{operation} {type_}")
                p.check(*expected(operation, type_, a, b))
                done(f"{operation} {type_} {a} {b}")
        for type_ in INTEGERS + REALS:
            a = some(type_)
            p.value(type_, a)
            p.code.append(f"negate {type_}")
            p.check(type_, -a if type_ in REALS else wrap(type_, -a))
            done(f"negate {type_} {a}")
            for to in INTEGERS + REALS:
                a = some(type_)
                if type_ in REALS and to in INTEGERS:
                    low, high = (-(1 << (BITS[to] - 1)), (1 << (BITS[to] - 1)) - 1) if to[0] == "i" else (0, (1 << BITS[to]) - 1)
                    a = random.choice([random.uniform(low, high * 0.99), random.uniform(0, 100)])
                    a = single(a) if type_ == "f32" else a
                    r = math.trunc(a)
                elif to in REALS:
                    r = single(a) if to == "f32" and type_ == "f64" else a
                    if type_ == "u64":        # just above the middle of two neighbours, lost if a half is rounded
                        a = random.choice([a, (1 << 63) + (1 << (39 if to == "f32" else 10)) + 1])
                    if type_ in INTEGERS:
                        r = nearest(a, 24 if to == "f32" else 53)
                else:
                    r = wrap(to, a)
                p.value(type_, a)
                p.code.append(f"convert {type_} {to}")
                p.check(to, r)
                done(f"convert {type_} {to} {a}")
    for type_ in REALS:
        for _ in range(8):
            a = abs(some(type_))
            p.value(type_, a)
            p.code.append(f"square_root {type_}")
            p.check(type_, single(math.sqrt(a)) if type_ == "f32" else math.sqrt(a))
            done(f"square_root {type_} {a}")
    return p.text(), what


def nearest(n, digits):       # float() rounds once, a second rounding to 24 digits would not be exact
    extra = max(abs(n).bit_length() - digits, 0)
    q, r = divmod(abs(n), 1 << extra)
    if 2 * r > 1 << extra or (2 * r == 1 << extra and q & 1):
        q += 1
    return float(q << extra) * (1 if n >= 0 else -1)


def expression():             # one deep expression with calls and conditions inside
    lines = []
    def build(size):
        if size == 0:
            n = random.randrange(-1000, 1000)
            lines.append(f"constant i32 {n}")
            return n
        kind = random.randrange(8)
        if kind == 0:
            b = build(size // 2)
            a = build(size // 2)
            lines.append("call difference 2 i32")
            return wrap("i32", a - b)
        if kind == 1:
            c = build(size // 3)
            lines.append("if i32")
            a = build(size // 3)
            lines.append("else")
            b = build(size // 3)
            lines.append("end")
            return a if c else b
        if kind == 2:
            a = build(size // 2)
            lines.append("local 0")
            b = build(size // 2)
            lines.append("assign i32\nlocal 0\nload i32\nadd i32\nadd i32")
            return wrap("i32", a + 2 * b)
        if kind == 3:
            a = build(size - 1)
            lines.append("procedure_address twice\ncall_address 1 i32")
            return wrap("i32", 2 * a)
        left = random.randrange(size)
        a = build(left)
        b = build(size - 1 - left)
        operation = random.choice(["add", "subtract", "multiply", "less", "xor"])
        lines.append(f"{operation} i32")
        return expected(operation, "i32", a, b)[1]
    result = build(random.choice([10, 60]))
    return lines, result


def expressions():
    p = Program()
    helpers = """procedure difference 0
parameter 0
load i32
parameter 1
load i32
subtract i32
return i32
end_procedure
procedure twice 8
local 4
parameter 0
load i32
store i32
local 4
load i32
duplicate
add i32
return i32
end_procedure
"""
    for _ in range(60):
        lines, result = expression()
        p.code += lines
        p.check("i32", result)
    return helpers + p.text(), list(range(61))


for name, (text, what) in (("operations", operations()), ("expressions", expressions())):
    status, output, _ = execute(name, text)
    if status or output:
        failures = [str(what[int(line)]) for line in output.split()[:10]]
        sys.exit(f"{name}, seed {SEED}: status {status}, wrong: {failures}")
    print(f"{name}: {len(what) - 1} correct results, seed {SEED}")

for path in sorted(glob.glob(f"{HERE}/ir/*.ir")):
    name = os.path.basename(path)[:-3]
    with open(path) as file, open(path[:-2] + "out", "rb") as wanted:
        status, output, _ = execute(name, file.read())
        if status or output != wanted.read():
            sys.exit(f"{name}: status {status}, output {output}")
    print(f"{name}: output as expected")
