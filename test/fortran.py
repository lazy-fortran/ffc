#!/usr/bin/env python3
"""Test of the Fortran mode: fortran.py BUILD FORTOS FORTRT

Each program has to print the same and end with the same status as when gfortran translates it: those in fortran/.
The compiler built with F1 and the one built with gfortran have to write the same text. The programs of ffc, translated by ffc, have to do so
too, which includes the Fortran mode itself. The random programs come from the generator for F1, the first number is shown."""
import concurrent.futures
import glob
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = f"{HERE}/../src"
BUILD, FORTOS, FORTRT = map(os.path.abspath, sys.argv[1:4])
CHAIN = f"{FORTOS}/build/x86_64"
RANDOM, TOGETHER = 24, 3     # programs, by one process
OWN = ["ir_to_a2", "c_to_a2", "store_library", "fortran_to_a2"]


def content(*names):
    text = b""
    for name in names:
        with open(name, "rb") as file:
            text += file.read()
    return text


with open(f"{SOURCE}/fortran/library/files.txt") as names:
    LIBRARY_SOURCE = content(*[f"{FORTRT}/{name}" for name in names.read().split()])
LIBRARY = content(f"{BUILD}/library.x86_64")
START = content(f"{SOURCE}/program_start.a2", *[f"{SOURCE}/fortran/library/{name}.a2" for name in ("memory", "system_call_x86_64", "float_state_x86_64")])


def run(command, data=b""):
    return subprocess.run(command, input=data, capture_output=True, timeout=300)    # against endless loops, CI has little processor time


def chain(program, data=b""):
    return run([f"{CHAIN}/starter", program], data)


def translate(name, source, program, library=LIBRARY):
    ours = chain(f"{BUILD}/fortran_to_a2", source + library)
    host = run([f"{BUILD}/host-fortran_to_a2"], source + library)
    if ours.returncode or host.returncode:
        sys.exit(f"FAIL: {name}: {(ours.stderr + host.stderr).decode()[-2000:]}")
    if ours.stdout != host.stdout:
        sys.exit(f"FAIL: {name}: the compilers built with F1 and gfortran write different texts")
    code = chain(f"{CHAIN}/a2", START + ours.stdout)
    if code.returncode:
        sys.exit(f"FAIL: {name}: {code.stderr.decode()[-2000:]}")
    with open(program, "wb") as file:
        file.write(code.stdout)
    return ours.stdout


def compare(path):
    name = os.path.basename(path)
    folder = f"{WORK}/{name}.files"
    os.mkdir(folder)
    program = f"{folder}/program"
    translate(name, content(path), program)
    got = chain(program)
    translate(name, content(path), f"{program}.whole", LIBRARY_SOURCE)
    whole = chain(f"{program}.whole")
    if (got.stdout, got.returncode) != (whole.stdout, whole.returncode):
        sys.exit(f"FAIL: {name}: other output if the library is translated with the program")
    own = path[:-4] + ".expected"                    # for what gfortran cannot translate
    if os.path.exists(own):
        if (got.stdout, got.returncode) != (content(own), 0):
            sys.exit(f"FAIL: {name}: status {got.returncode}, {got.stdout}")
        return
    checks = ["-fcheck=all"] if name.endswith("_too_short.f90") else []
    standard = "gnu" if content(path).startswith(b"!$fo language(gnu)") else "f2018"
    if standard == "gnu":
        checks.append("-fcray-pointer")
    if b"structures(dec)" in content(path)[:40]:
        checks.append("-fdec" if b"formats(old)" in content(path)[:60] else "-fdec-structure")
    host = run(["gfortran", "-w", "-fcoarray=single", *checks, f"-std={standard}", f"-J{folder}", "-o", f"{program}.host", path, f"{FORTOS}/tests/host/bytes.f90"])
    if host.returncode:
        sys.exit(f"FAIL: {name}: gfortran: {host.stderr.decode()}")
    expected = run([f"{program}.host"])
    if (got.stdout, got.returncode) != (expected.stdout, expected.returncode):
        for number, (a, b) in enumerate(zip(got.stdout.splitlines() + [b""], expected.stdout.splitlines() + [b""]), 1):
            if a != b:
                sys.exit(f"FAIL: {name}: line {number}: {a}, by gfortran {b}")
        sys.exit(f"FAIL: {name}: status {got.returncode} instead of {expected.returncode}")


def build_generator():
    built = run(["gfortran", "-O1", f"-J{WORK}", "-o", f"{WORK}/random_programs", f"{FORTOS}/tests/tools.f90", f"{FORTOS}/tests/chain/random_programs.f90"])
    if built.returncode:
        sys.exit(f"FAIL: generator: {built.stderr.decode()}")


def test_random_programs(first):
    """The generator of FortOS translates with BUILD/f1 and BUILD/a2, here with ffc behind these names. It adds the library of F1 to the
    text, which the line END separates"""
    folder = f"{WORK}/random-{first}"
    os.mkdir(folder)
    with open(f"{folder}/library.f90", "wb") as file:
        file.write(LIBRARY)
    with open(f"{folder}/start.a2", "wb") as file:
        file.write(START)
    scripts = {
        "f1": f"cat - {folder}/library.f90 | {CHAIN}/starter {BUILD}/fortran_to_a2 && echo '; END'",
        "a2": f"sed '/^; END$/,$d' | cat {folder}/start.a2 - | {CHAIN}/starter {CHAIN}/a2",
        "run": f'case $1 in {folder}/f1 | {folder}/a2) exec "$1";; *) exec {CHAIN}/starter "$1";; esac'}
    for name, line in scripts.items():
        with open(f"{folder}/{name}", "w") as file:
            file.write(f"#!/bin/sh\n{line}\n")
        os.chmod(file.name, 0o755)
    result = subprocess.run([f"{WORK}/random_programs", folder, "f1", str(first), str(TOGETHER)], cwd=FORTOS, capture_output=True,
                            timeout=600, env={**os.environ, "RUN": f"{folder}/run", "RUNTIME": "/dev/null"})
    if result.returncode:
        sys.exit(f"FAIL: random programs: {(result.stdout + result.stderr).decode()[-2000:]}")


with tempfile.TemporaryDirectory() as WORK, concurrent.futures.ThreadPoolExecutor() as pool:
    names = sorted(glob.glob(f"{HERE}/fortran/*.f90"))
    own = dict(zip(OWN, pool.map(lambda name: translate(name, content(f"{BUILD}/{name}.f90"), f"{WORK}/{name}"), OWN)))
    if run([f"{BUILD}/host-store_library"], LIBRARY_SOURCE).stdout != LIBRARY:
        sys.exit("FAIL: store_library built with gfortran writes another library")
    first = random.randrange(10**6)
    list(pool.map(compare, names))
    build_generator()
    list(pool.map(test_random_programs, range(first, first + RANDOM, TOGETHER)))
    for name in OWN:
        again = chain(f"{WORK}/fortran_to_a2", content(f"{BUILD}/{name}.f90") + LIBRARY)
        if again.stdout != own[name]:
            sys.exit(f"FAIL: {name}: ffc translated by ffc writes another text {again.stderr.decode()[-2000:]}")
print(f"Fortran: {len(names)} programs and random ones from {first} on as with gfortran, ffc translates itself to equal bytes")
