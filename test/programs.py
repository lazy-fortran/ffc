#!/usr/bin/env python3
"""The program collection of FortFront: programs.py BUILD FORTOS COLLECTION [AREA] [-l]

Counts the programs that print the same and end with the same status as when gfortran translates them, and shows why ffc rejects the
others. A program that ffc translates to something wrong is a failure, unless it is in UNDEFINED. -l lists all that are not right. AREA is
the name of a file without .txt. The results of gfortran are kept in BUILD/gfortran."""
import collections
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
arguments = [a for a in sys.argv[1:] if a != "-l"]
BUILD, FORTOS, COLLECTION = map(os.path.abspath, arguments[:3])
AREA = arguments[3] if len(arguments) > 3 else "*"
CHAIN = f"{FORTOS}/build/x86_64"
CACHE = f"{BUILD}/gfortran"
UNDEFINED = {                                        # the standard leaves the result open
    "real_numbers: if inside do loop",               # prints a random number
    "real_numbers: intrinsics timing",               # prints times
    "arrays: control flow associate construct",      # prints variables without a value
    "statements: undefined var segfault",            # the same
    "formats: reject namelist 01 14",                # the same
    "statements: if condition identifiers",          # compares variables without a value
    "pointers: pointer assignment if",               # asks for the state of a pointer without one
    "formats: e descriptor 3",                       # digits of the exponent for a width of 0, gfortran 14 and 16 differ
    "formats: io implied do print 5"}                # a format without a descriptor for the value: what is printed before the error

TOO_LARGE = {
    "texts: huge intrinsic 2",                       # prints 2 GB
    "allocatable: integer character width"}          # a text of 4 GB, more memory than a CI machine has


def run(command, data=b"", folder=None):
    try:
        result = subprocess.run(command, input=data, capture_output=True, timeout=20, cwd=folder)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return 124, b"", b"takes too long"


def expected(source):
    path = f"{CACHE}/{hashlib.sha256(source).hexdigest()[:20]}"
    if os.path.exists(path):
        with open(path) as file:
            status, output = json.load(file)
        return status, output.encode("latin-1")
    with tempfile.TemporaryDirectory() as work:
        with open(f"{work}/a.f90", "wb") as file:
            file.write(source)
        status, output, _ = run(["gfortran", "-w", "-std=gnu", "-fcoarray=single", "-o", "a", "a.f90"], folder=work)
        status, output = (-1, b"") if status else run(["./a"], folder=work)[:2]
    with open(path, "w") as file:
        json.dump([status, output.decode("latin-1")], file)
    return status, output


def judge(source, library, start):
    status, output = expected(source)
    if status == -1:
        return "not by gfortran", ""
    code, text, message = run([f"{BUILD}/host-fortran_to_a2"], source + b"\n" + library)
    if code:
        lines = message.decode(errors="replace").splitlines() or ["no message"]
        return "rejected", re.sub(r"^\S*\d+(:\d+)?: ", "", lines[0])
    code, program, message = run([f"{CHAIN}/starter", f"{CHAIN}/a2"], start + text)
    if code:
        return "rejected", "a2: " + message.decode(errors="replace")[:80]
    with tempfile.TemporaryDirectory() as work:
        with open(f"{work}/a", "wb") as file:
            file.write(program)
        got = run([f"{CHAIN}/starter", "a"], folder=work)
    if got[:2] == (status, output):
        return "right", ""
    if got[1] != output:
        for a, b in zip(got[1].splitlines() + [b""], output.splitlines() + [b""]):
            if a != b:
                return "wrong", f"{a[:200].decode(errors='replace')!r} instead of {b[:200].decode(errors='replace')!r}"
    return "wrong", f"status {got[0]} instead of {status} {got[2][-60:]}"


def content(*paths):
    return b"".join(open(path, "rb").read() for path in paths)


def main():
    os.makedirs(CACHE, exist_ok=True)
    library = content(f"{BUILD}/library.x86_64")
    folder = f"{HERE}/../src/fortran/library"
    start = content(f"{HERE}/../src/program_start.a2", f"{folder}/memory.a2", f"{folder}/system_call_x86_64.a2", f"{folder}/float_state_x86_64.a2")
    programs = []
    for path in sorted(glob.glob(f"{COLLECTION}/{AREA}.txt")):
        for part in open(path, encoding="utf-8").read().split("--- program: ")[1:]:
            name, source = part.split("\n", 1)
            name = f"{os.path.basename(path)[:-4]}: {name}"
            if name not in TOO_LARGE:
                programs.append((name, source.encode()))
    with concurrent.futures.ThreadPoolExecutor() as pool:
        results = list(pool.map(lambda p: judge(p[1], library, start), programs))
    counts = collections.Counter(kind for kind, _ in results)
    areas = collections.defaultdict(collections.Counter)
    for (name, _), (kind, _) in zip(programs, results):
        areas[name.split(":")[0]][kind] += 1
    for area, count in areas.items():
        print(f"{area:22}", *(f"{kind} {n:4}" for kind, n in sorted(count.items())))
    print(f"{'all':22}", *(f"{kind} {n:4}" for kind, n in sorted(counts.items())))
    for reason, n in collections.Counter(why.split(": ")[1 if ": " in why else 0] for kind, why in results if kind == "rejected").most_common(25):
        print(f"{n:5} {reason}")
    if "-l" in sys.argv:
        for (name, _), (kind, why) in zip(programs, results):
            if kind in ("wrong", "rejected"):
                print(f"{name}: {kind} {why}")
    wrong = [f"{name}: {why}" for (name, _), (kind, why) in zip(programs, results) if kind == "wrong" and name not in UNDEFINED]
    if wrong or not counts["right"]:
        sys.exit("FAIL: programs:\n" + "\n".join(wrong[:20]))


main()
