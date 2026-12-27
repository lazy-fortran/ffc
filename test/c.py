#!/usr/bin/env python3
"""Test of the C mode: c.py BUILD CHAIN FORTRT

Each program in c/ has to print the same and end with the same status as when gcc translates it. The compiler built with F1 and the one built
with gfortran, which checks every index, have to write the same text. The same holds for the program as WebAssembly module, run by Node. linux/system.c uses files, processes and
signals: it has to do the same in the Linux layer of FortOS as on Linux with gcc. Invalid programs have to be rejected with the right line."""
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
LINUX = [f"library/{name}.c" for name in "linux/start linux/streams linux/files linux/processes linux/users".split()]
LIBRARY = [f"library/{name}.c" for name in "start files memory sort text numbers math time".split()]
MODULES = f"{CHAIN}/../../chain/webassembly/run.js"
LAYER = ["node", f"{CHAIN}/../../chain/webassembly/linux.js", f"{CHAIN}/webassembly/linux"]
INVALID = {
    "undeclared name": ("int main(void) {\n  return a;\n}\n", 2),
    "missing semicolon": ("int a\nint b;\n", 2),
    "assignment to a number": ("void f(void) {\n\n  3 = 4;\n}\n", 3),
    "missing member": ("struct s { int a; } s;\nint f(void) { return s.b; }\n", 2),
    "call of a number": ("int f(int a) { return a(1); }\n", 1),
    "open condition": ("#if 1\nint a;\n", None),
    "missing file": ('int a;\n#include "none.h"\n', 2),
}


def archive(files, mode=0o644):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = mode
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


def translate(name, commands, files):
    data = archive({"commands": commands.encode()} | files)
    ours = chain(f"{BUILD}/c_to_a2", data)
    host = subprocess.run([f"{BUILD}/host-c_to_a2"], input=data, capture_output=True)
    if ours.returncode or host.returncode:
        fail(name, commands[:2], (ours.stderr + host.stderr).decode()[-2000:])
    if ours.stdout != host.stdout:
        fail(name, "the compilers built with F1 and gfortran do not write the same")
    return ours.stdout


headers = {}
for folder, _, names in os.walk(LIBRARY_FOLDER):
    for name in names:
        path = os.path.join(folder, name)
        headers["library/" + os.path.relpath(path, LIBRARY_FOLDER)] = content(path)

with tempfile.TemporaryDirectory() as work:
    names = sorted(os.listdir(f"{HERE}/c"))
    for name in names:
        commands = " ".join(["-I library/include", name] + LIBRARY)
        files = {name: content(f"{HERE}/c/{name}")} | headers
        program = chain(f"{CHAIN}/a2", content(f"{C}/program_start.a2") + translate(name, commands, files))
        if program.returncode:
            fail(name, program.stderr.decode()[-2000:])
        with open(f"{work}/program", "wb") as file:
            file.write(program.stdout)
        with open(f"{work}/program.wasm", "wb") as file:
            file.write(translate(name, "-W " + commands, files))
        runs = {"machine code": [f"{CHAIN}/starter", f"{work}/program"], "module": ["node", MODULES, f"{work}/program.wasm"]}
        subprocess.run(["gcc", "-w", "-O0", "-fsigned-char", "-o", f"{work}/{name}.gcc", name, "-lm"], cwd=f"{HERE}/c", check=True)
        expected = subprocess.run([f"{work}/{name}.gcc"], cwd=work, capture_output=True)
        for kind, command in runs.items():
            got = subprocess.run(command, input=archive({"arguments": b"program"}), capture_output=True, timeout=60)
            if not got.stdout:
                fail(name, "as", kind, "status", got.returncode, got.stderr.decode()[-2000:])
            with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
                printed = tar.extractfile("-").read()
            if (printed, got.returncode) == (expected.stdout, expected.returncode):
                continue
            for a, b in zip(printed.splitlines() + [b""], expected.stdout.splitlines() + [b""]):
                if a != b:
                    fail(name, "as", kind, f"\n{a}\n{b} by gcc")
            fail(name, "as", kind, "status", got.returncode, "instead of", expected.returncode)
    flags = "-W -I library/include "
    modules = {name: translate(name, flags + " ".join([name] + LINUX + LIBRARY[2:]), {name: content(f"{HERE}/linux/{name}")} | headers)
               for name in ("system.c", "sh.c")}
    subprocess.run(["gcc", "-w", "-O0", "-D_GNU_SOURCE", "-o", f"{work}/system", f"{HERE}/linux/system.c"], check=True)
    os.mkdir(f"{work}/empty")
    given = ["one", "two words"]
    expected = subprocess.run([f"{work}/system"] + given, cwd=f"{work}/empty", stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    layer = archive({"arguments": "\n".join(["", "program"] + given + [""]).encode(), ".program": modules["system.c"], "bin/sh": modules["sh.c"]}, 0o755)
    got = subprocess.run(LAYER, input=layer, capture_output=True, timeout=60)
    if not got.stdout:
        fail("system.c in the Linux layer", got.returncode, got.stderr.decode()[-2000:])
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
        printed = tar.extractfile("-").read()
    if (printed, got.returncode) != (expected.stdout, expected.returncode):
        fail("system.c in the Linux layer", got.returncode, printed.decode(), "\nby gcc", expected.returncode, expected.stdout.decode())
    for name, (text, line) in INVALID.items():
        got = chain(f"{BUILD}/c_to_a2", archive({"commands": b"a.c", "a.c": text.encode()}))
        if got.returncode == 0 or (line and f"a.c:{line}:" not in got.stderr.decode()):
            fail(name, got.returncode, got.stderr.decode())
print(f"C: {len(names)} programs as with gcc, 1 in the Linux layer, {len(INVALID)} invalid ones rejected")
