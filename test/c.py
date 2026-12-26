#!/usr/bin/env python3
"""Test of the C mode: c.py BUILD CHAIN FORTRT

Each program in c/ has to print the same and end with the same status as when gcc translates it. The compiler built with F1 and the one built
with gfortran, which checks every index, have to write the same text. Invalid programs have to be rejected with the right line."""
import io
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
C = f"{HERE}/../src"
BUILD, CHAIN, FORTRT = map(os.path.abspath, sys.argv[1:4])
LIBRARY_FOLDER = f"{FORTRT}/../c"
LIBRARY = [f"library/{name}.c" for name in "start files memory sort text numbers math".split()]
INVALID = {
    "undeclared name": ("int main(void) {\n  return a;\n}\n", 2),
    "missing semicolon": ("int a\nint b;\n", 2),
    "assignment to a number": ("void f(void) {\n\n  3 = 4;\n}\n", 3),
    "missing member": ("struct s { int a; } s;\nint f(void) { return s.b; }\n", 2),
    "call of a number": ("int f(int a) { return a(1); }\n", 1),
    "open condition": ("#if 1\nint a;\n", None),
    "missing file": ('int a;\n#include "none.h"\n', 2),
}


def archive(files):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return output.getvalue()


def content(name):
    with open(name, "rb") as file:
        return file.read()


def fail(name, *output):
    print("FAIL:", name, *output)
    sys.exit(1)


def chain(program, data):
    return subprocess.run([f"{CHAIN}/starter", program], input=data, capture_output=True, timeout=60)


headers = {}
for folder, _, names in os.walk(LIBRARY_FOLDER):
    for name in names:
        path = os.path.join(folder, name)
        headers["library/" + os.path.relpath(path, LIBRARY_FOLDER)] = content(path)

with tempfile.TemporaryDirectory() as work:
    names = sorted(os.listdir(f"{HERE}/c"))
    for name in names:
        commands = " ".join(["-I library/include", name] + LIBRARY).encode()
        data = archive({"commands": commands, name: content(f"{HERE}/c/{name}")} | headers)
        ours = chain(f"{BUILD}/c_to_a2", data)
        host = subprocess.run([f"{BUILD}/host-c_to_a2"], input=data, capture_output=True)
        if ours.returncode or host.returncode:
            fail(name, (ours.stderr + host.stderr).decode()[-2000:])
        if ours.stdout != host.stdout:
            fail(name, "the compilers built with F1 and gfortran write different texts")
        program = chain(f"{CHAIN}/a2", content(f"{C}/program_start.a2") + ours.stdout)
        if program.returncode:
            fail(name, program.stderr.decode()[-2000:])
        with open(f"{work}/program", "wb") as file:
            file.write(program.stdout)
        got = chain(f"{work}/program", archive({"arguments": b"program"}))
        with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
            printed = tar.extractfile("-").read()
        subprocess.run(["gcc", "-w", "-O0", "-fsigned-char", "-o", f"{work}/{name}.gcc", name, "-lm"], cwd=f"{HERE}/c", check=True)
        expected = subprocess.run([f"{work}/{name}.gcc"], cwd=work, capture_output=True)
        if (printed, got.returncode) != (expected.stdout, expected.returncode):
            for a, b in zip(printed.splitlines() + [b""], expected.stdout.splitlines() + [b""]):
                if a != b:
                    fail(name, f"\n{a}\n{b} by gcc")
            fail(name, "status", got.returncode, "instead of", expected.returncode)
    for name, (text, line) in INVALID.items():
        got = chain(f"{BUILD}/c_to_a2", archive({"commands": b"a.c", "a.c": text.encode()}))
        if got.returncode == 0 or (line and f"a.c:{line}:" not in got.stderr.decode()):
            fail(name, got.returncode, got.stderr.decode())
print(f"C: {len(names)} programs as with gcc, {len(INVALID)} invalid ones rejected")
