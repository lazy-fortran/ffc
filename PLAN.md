# Plan of ffc

ffc and FortFront are rewritten in a small subset of Fortran with an intermediate representation.
[DESIGN.md](DESIGN.md) gives the reasons and the target. The present compiler in `src/` stays usable until the new one is
better, gets no new language features and is then deleted.

## Destination

Compile, link and correctly execute all of Fortran 2023, including the parallel facilities, and
the accepted modes of Lazy Fortran. Reject invalid programs with a reason. Parity with Flang
and LFortran as defined in the design, for native code, GPUs and WebAssembly. Buildable from machine code
in the chain of [FortOS](https://github.com/lazy-fortran/fortos).

## Present compiler

State on 3 December 2026, from the four-suite run on sCluster (gfortran 16.2
reference, 60 s timeout, [dashboard](docs/PARITY_STATUS.md)):

| Suite | Programs | PASS | Evaluated pass rate | Unexpected FAIL |
| --- | ---: | ---: | ---: | ---: |
| fortfront-f90 | 634 | 375 | 98.9% | 3 |
| fortfront-lf | 267 | 223 | 83.5% | 0 |
| lfortran | 4280 | 1489 | 39.6% | 36 |
| gfortran-dg | 5938 | 1629 | 44.9% | 116 |

The expected failures in `test/conformance/` remain the measure for both compilers. Only
wrong results that affect a user of the present compiler are still repaired.

## Steps

The new source is written in `compiler/` here and in `frontend/` in FortFront. The old and the new compiler run the same tests.
All work is done on Linux x86-64 with fast local tests.

### 1. Core

- [ ] FortFront: tokens, tree, names, types and checks for Core and the features of the kernel.
- [x] IR with text form, output in the language of A2.
- [x] [C mode](compiler/C.md) on the same IR. It translates GCC 4.0.4.
- [ ] Translation to IR, machine code for x86-64, executable file, assembler of the chain.
- [ ] Fortran mode: the typed tree of Core to the IR, in `compiler/fortran/`.
- [ ] Runtime: memory, bytes and strings, in `compiler/fortran/library/` until [fortrt](https://github.com/lazy-fortran/fortrt)
      replaces it.

Done when the core files translate themselves twice with identical bytes, and the result equals
the one that starts from gfortran, Flang and LFortran.

**Decision B.** Continue only with at most 30,000 code lines, in Core throughout, and if
a fresh reader can explain any chosen procedure. Otherwise the present compiler stays.

### 2. FortOS

- [ ] The compiler F1 of FortOS builds the core files. Kernel shell built by ffc.

Runs in parallel with step 3 and does not delay it.

### 3. Second output

- [ ] LLVM IR as text, read by LLVM and LIRIC. Every test runs with machine code and with LLVM, for real
      numbers without fused operations.

Done when all tests of step 1 agree on both paths.

### 4. Language by area

One area at a time, complete before the next. First real numbers and arrays, then in the order of the number
of programs that an area makes work. Areas: real and complex numbers, arrays, strings of
variable length, input and output, derived types with classes, generic procedures, modules and submodules, intrinsic
functions, C interface, templates and requirements of the Fortran 2028 draft, older features (`common`, `entry`, `equivalence`), Lazy Fortran.

Procedures for several types come from two features with one mechanism: requirements are checked once in FortFront, then one version is created
for each type. Templates come first. [Traits](https://github.com/lazy-fortran/standard/blob/main/docs/traits-proposal.md) follow as an extension when their syntax is settled,
with the method tables of classes for a choice while the program runs.

After arrays, a numerical loop must reach the speed of Flang with LLVM.

**Decision C**, after arrays and input/output: extrapolate the size. Above 120,000 lines the
design of the largest area is revised first.

### 5. Replacement

- [ ] The safety analysis reads the new tree and gives the same findings on its test programs.
- [ ] The new compiler passes every program that the old one passes.
- [ ] fluff, fo and fortad use the new FortFront.
- [ ] Delete the old `src/`, `runtime/ffc_runtime.c`, the bindings to LIRIC, the documents that describe
      them, and close their issues.

### 6. WebAssembly

- [ ] Own output. FortUI and FortShell in the browser built with ffc.

### 7. Parity

- [ ] OpenMP, `do concurrent` on GPUs, images, debug information, macOS and Windows.
- [ ] Rows of the table in the design, one test each.

The code generator for AArch64 follows after step 4, RISC-V only for FortOS and at the end.

## Tests

- One edit and its tests take about 5 s.
- A test compares output with gfortran or with the standard. A new test fails without the change.
- The IR text allows tests of the front half without output and of the output without source.
- Randomly generated programs run on both output paths and are compared.
- The complete collections are not run. Each change runs the programs of its area and a changing sample of those that
  passed before. The lists in `test/conformance/` are the running record
  ([docs/CONFORMANCE.md](docs/CONFORMANCE.md)).

## Ownership

| Project | Task |
|---|---|
| FortFront | meaning of the source, all checks, typed tree. Also used by fluff, fo and fortad |
| ffc | IR, outputs, commands |
| fortrt | runtime library, also for programs of other compilers, and the C library for C programs of ffc |
| LIRIC | fast execution of LLVM IR, optional |
| fo, fx | building, testing, stored results |
| FortOS | chain up to F1, definition of Core, kernel |
| [standard](https://github.com/lazy-fortran/standard) | Lazy Fortran |

A defect is repaired in the project that causes it.
