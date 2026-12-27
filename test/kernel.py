#!/usr/bin/env python3
"""The kernel of FortOS translated by ffc instead of F1. kernel.py BUILD FORTOS FORTRT

It has to give the same session, and to build the chain and the kernel by F1 from the seed with the same bytes as on Linux. This runs its files,
shell, processes and the calls of assembly."""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD, FORTOS, FORTRT = (os.path.abspath(path) for path in sys.argv[1:4])
SOURCE = os.path.join(HERE, "..", "src")
CHAIN = f"{FORTOS}/build/x86_64"


def content(*paths):
    return b"".join(open(path, "rb").read() for path in paths)


def run(program, text):
    result = subprocess.run([f"{CHAIN}/starter", program], input=text, capture_output=True, timeout=60)
    return result.returncode, result.stdout, result.stderr.decode(errors="replace")[-1000:]


assembly = subprocess.run(["make", "-s", "-C", FORTOS, "--no-print-directory", "--eval", "list-hardware:;@echo $(HARDWARE)", "list-hardware"],
                          capture_output=True, text=True, check=True, env={k: v for k, v in os.environ.items() if not k.startswith("MAKE")})
hardware = [f"{FORTOS}/{path}" for path in assembly.stdout.split()]
library = f"{SOURCE}/fortran/library"
files = content(f"{library}/files.txt").decode().split()
status, text, message = run(f"{BUILD}/fortran_to_a2", content(f"{CHAIN}/kernel.f90", *[f"{FORTRT}/{name}" for name in files]))
if status:
    sys.exit(f"FAIL: kernel: ffc: {message}")
status, program, message = run(f"{CHAIN}/a2", content(f"{SOURCE}/program_start.a2", f"{library}/memory.a2", f"{library}/system_call_x86_64.a2") + text +
                               content(f"{library}/for_assembly.a2", *hardware))
if status:
    sys.exit(f"FAIL: kernel: a2: {message}")
with tempfile.TemporaryDirectory() as work:
    kernel = work + "/kernel"
    with open(kernel, "wb") as file:
        file.write(program)
    status, output, message = run(kernel, content(f"{FORTOS}/tests/kernel/session.txt"))
    if status != 3 or output != content(f"{FORTOS}/tests/kernel/session.out"):
        sys.exit(f"FAIL: kernel: session: status {status}, {output[-1000:]}, {message}")
    names = "seed a1 a2 f0 f1 kernel"
    status, output, message = run(kernel, content(f"{CHAIN}/tape") + f"build build.txt\nhash {names}\n".encode())
    for name in names.split():
        if hashlib.sha256(content(f"{CHAIN}/{name}")).hexdigest().encode() not in output:
            sys.exit(f"FAIL: kernel: {name} built in the kernel differs: {output[-1000:]}, {message}")
print(f"FortOS: kernel by ffc with {len(program)} bytes, the same session and the same chain built inside")
