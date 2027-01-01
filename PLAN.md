# Plan of ffc

[DESIGN.md](DESIGN.md) describes the target. Each step is first made to work, then made fast by measurement.

## Destination

Compile, link and correctly execute all of Fortran 2023, including the parallel facilities, and
the accepted modes of Lazy Fortran. Reject invalid programs with a reason. Parity with Flang
and LFortran as defined in the design, for native code, GPUs and WebAssembly. Buildable from machine code
in the chain of FortOS.

## Steps

Work is tested on Linux x86-64 and macOS ARM64.

### 1. Small compiler

- [x] FortFront: tokens, tree, names, types and checks for F1.
- [ ] The same for the additional features of the kernel.
- [x] IR with text form, output in the language of A2.
- [x] [C mode](docs/c.md) on the same IR. It translates GCC 4.0.4.
- [ ] Translation to IR, machine code for x86-64, executable file, assembler of the chain.
- [x] [Fortran mode](docs/fortran.md): the typed tree of F1 to the IR. ffc translates itself, and the compilers built by F1, gfortran, Flang, LFortran and ffc write equal
      bytes.
- [x] Strings, `stop` and text of numbers in [fortrt](https://github.com/lazy-fortran/fortrt).
- [ ] Memory in Fortran, in fortrt.
- [x] Tests in Fortran instead of Python

Done when the files of the small compiler translate themselves twice with identical bytes, and the result equals
the one that starts from gfortran, Flang and LFortran.

**Decision B.** Continue only with at most 30,000 code lines, in F1 throughout, and if
a fresh reader can explain any chosen procedure. Otherwise the design is revised first.

### 2. FortOS

- [x] The compiler [F1](chain/f1.f90) builds `fortran_to_a2` from [fortseed](https://github.com/lazy-fortran/fortseed), and that one builds everything else. ffc builds the kernel.

Runs in parallel with step 3 and does not delay it.

- [x] C library of the C mode in [fortrt](https://github.com/lazy-fortran/fortrt/tree/main/c).
- [ ] C and Fortran modules in one program, so that this library can be replaced by Fortran file by file.
- [x] FortOS as a target of the command: object files, archives and an [own linker](src/driver/image_linker.f90) with final addresses.
- [x] The command as a program of FortOS. It translates itself there to the same bytes as on Linux, in 15.0 s instead of 16.6 s.
- [ ] Procedures that nobody calls left out of a program. Data shared with the file of the program until somebody writes to them.
- [ ] Machine code from the IR without the text of A2 in between.
- [ ] `threadprivate` on Linux at an address of the thread. Each use asks the library now.
- [ ] GCC and Linux built inside FortOS from the GCC that ffc translates.

### 3. Second output

- [ ] LLVM IR as text, read by LLVM and LIRIC. Every test runs with machine code and with LLVM, for real
      numbers without fused operations.

Done when all tests of step 1 agree on both paths.

- [ ] Time of each stage measured in the tests, with a limit per line.
- [ ] Machine code directly from the IR instead of A2 text. A2 remains for the chain and as a second judge.
      Now in the [plan of fortback](https://github.com/lazy-fortran/fortback/blob/main/PLAN.md).
- [x] Runtime library translated once, not read with each program. It is still text for A2, not yet machine code.
- [ ] Optimisation in ffc as listed in the [design](DESIGN.md#two-speeds), each pass with its measured gain.
      Now in [fortback](https://github.com/lazy-fortran/fortback).

- [x] Folder `back/` without use of `c/` and `fortran/`, checked by a test. Done on 2026-12-29 by moving the back end
      to [fortback](https://github.com/lazy-fortran/fortback) with its history and its golden test.
- [ ] Calling convention of the system, object files, lines in DWARF.
- [ ] Fortran interfaces from C headers, sizes and offsets compared with the compiler of the system.
- [ ] C parser and directives generated from the draft of the standard. The hand-written parser goes if output is equal for binutils, GCC, musl and BusyBox, and time is not longer:
      at present 124,000 lines with headers in 44 ms.

### Generics and inferred types

All of them end in FortFront: the program table contains only types that are known and versions that are complete. So fortback, the facts and the
[versions](DESIGN.md#specialised-versions) need no change for a new form.

| Language feature | Code | State |
|---|---|---|
| templates and requirements of the Fortran 2028 draft | one version for each `instantiate`, equal ones once | in use, follows each new draft |
| [traits](https://github.com/lazy-fortran/standard/blob/main/docs/traits-proposal.md), `type(T)` | the same versions, with the methods found by `implements` | after the syntax is settled in [Traits-for-Fortran](https://github.com/difference-scheme/Traits-for-Fortran) |
| traits, `class(ITrait)` | the rules for [polymorphism](DESIGN.md#polymorphism). `sealed` says that no further type exists | with the above |
| `f{T}(...)` | version for the types at the call | with traits |
| [inferred types](https://github.com/lazy-fortran/standard/blob/main/docs/lfortran-infer.md): `x := 5`, first assignment, statements without `program` | the declaration is written into the table before the types are checked | next, with the text of the standard repository as the test |

- [ ] **T1 Inferred types** complete: numbers, strings, arrays, objects, results of functions, shadowing in inner scopes, the error for a second `:=`. `--infer` as in LFortran.
      The interactive mode uses them.
- [ ] **T2 Drafts of Fortran 2028:** each constraint of the clause on templates has an accepted and a rejected program.
- [ ] **T3 Traits:** `implements`, `sealed`, sets of types, then `class(ITrait)`.
- [ ] **T4 Templates in the runtime library and in fortnum**, so that one text serves all kinds. The size of the versions is measured.

### Library

The [design](DESIGN.md#one-library-three-ways-in) replaces the chain of processes. Each step is merged alone and keeps all suites and the bytes of the programs.

- [ ] **L1 Second call.** Every module sets up its state in one procedure. A test translates all programs of the collection in one process, in two
      orders, and compares the bytes with those of single processes.
- [ ] **L2 Mistakes as data** in FortFront, module by module, then in ffc. The invalid programs of fortsuite are the test. The repeated starts and the gaps go.
- [ ] **L3 Interface** `compile(source, options, result, messages)`. The command becomes a small program that calls it. Options are a record and
      no longer a first line of the source.
- [ ] **L4 Runtime library once:** its program table and machine code are read as they are and not parsed.
- [ ] **L5 Executable files** written by ffc, with the runtime library linked in advance.
- [ ] **L6 fo** moves from the FortFront of before December 2026 to the present one, then hands its tables over.
- [ ] **L7 Procedures by hash:** only changed ones are translated and exchanged in the finished program.
- [x] **L8 Several procedures at once** in threads of fortback.
- [ ] The work arrays of a thread in a record instead of `threadprivate`, which takes 57 % of the time to compile on macOS.
- [ ] `-fsyntax-only` ends behind FortFront. It now translates the whole program.
- [ ] **L9 Facts:** the table and its three origins. First ranges and shared memory, which the vector pass now finds again for itself.
- [ ] **L10 Safe by default.** At present an index outside its array is not noticed without `-fcheck=bounds`. First the cost is measured on the 32 programs of the speed test,
      then checks move in front of loops, then they become the default. The speed test names both numbers.
- [ ] **L11 Versions**, in this order: conditions fixed during a loop move in front of it (fortback), `class` calls become comparisons with the known types,
      the bodies are copied, then the whole program through fo.
- [ ] **L12 Translation to memory:** `prepare` and `exchange`, the interpreter mode without a file, then versions for values known only at run time.

### 4. Language by area

The state of each area is in [docs/fortran.md](docs/fortran.md#state). Next: functions that make a new shape, mathematical functions, `namelist`,
`common` and `equivalence`, `final`, statement functions.

One area at a time, complete before the next. First real numbers and arrays, then in the order of the number
of programs that an area makes work. Areas: real and complex numbers, arrays, strings of
variable length, input and output, derived types with classes, generic procedures, modules and submodules, intrinsic
functions, C interface, templates and requirements of the Fortran 2028 draft, older features (`common`, `entry`, `equivalence`), Lazy Fortran.

Procedures for several types come from two features with one mechanism: requirements are checked once in FortFront, then one version is created
for each type. Templates come first. [Traits](https://github.com/lazy-fortran/standard/blob/main/docs/traits-proposal.md) follow as an extension when their syntax is settled,
with the method tables of classes for a choice while the program runs.

After arrays, a numerical loop must reach the speed of Flang with LLVM, and at most 1.25 times its time with the optimisation of ffc.

**Decision C**, after arrays and input/output: extrapolate the size. Above 120,000 lines the
design of the largest area is revised first.

### 5. Users

- [ ] Checks while the program runs (step L10), left out at the places that [fortcheck](https://github.com/lazy-fortran/fortcheck) has proven.
- [ ] fortad uses the new FortFront. For fo see step L6.

### 6. WebAssembly

Runs in parallel with the other steps, because FortOS compiles and runs C and Fortran programs in the browser with it.

- [x] Own output from the IR for both languages. Lua and SQLite, compiled from C, run as modules.
- [x] `longjmp`: an exception that the procedure with `setjmp` receives. It goes on at the part behind the call.
- [ ] Numbers and types of the instructions generated from the specification, one table for FortOS and ffc.
- [ ] Fortran programs, with memory in Fortran in fortrt.
- [ ] Option for ISO C alone. C11 as far as Python needs it: compound literals, `_Generic`, atomics, thread storage.
- [ ] `fork`: a program saves its calls and goes on from a copy. Designed together with FortOS first.
- [ ] Variables in WebAssembly variables instead of memory where no address is taken. Speed compared with LLVM.
- [ ] FortUI and FortShell in the browser built with ffc.

### 7. Parity

- [ ] OpenMP on threads, tested with LLVM's library and with that of fortrt. `do concurrent` on GPUs with steps G0 to G4 of [fortback](https://github.com/lazy-fortran/fortback/blob/main/PLAN.md#graphics-processors), images, debug information, macOS and Windows.
- [ ] Rows of the table in the design, one test each.
- [ ] The programs of [fortsuite](https://github.com/lazy-fortran/fortsuite) that are not right yet, in the order of [#1102](https://github.com/lazy-fortran/ffc/issues/1102).

### 8. ARM64

- [x] Programs for Linux from the seed on, without C. ffc translates itself there.
- [x] The same on macOS, where a starter loads the programs. ffc translates itself there.
- [ ] Object files, the calls of the C convention and the command `ffc` on Linux.
- [x] macOS: Mach-O, the command `ffc`, fortsuite on a Mac.
- [x] NEON.
- [ ] Measurements on the generations of Macs.

RISC-V follows with the same steps.

### 9. Speed of large programs

In this order. MILCA is the measure: about 540 tests that take longer than 0.5 s, compared with gfortran `-O3`.

- [ ] MILCA clearly faster than with gfortran, as geometric mean and as sum over all tests. In January 2027 the 174 tests that take gfortran 1 to 5 s took 1.16 times as long.
- [ ] MILCA built in a small part of the time gfortran takes, measured with each step that makes its code faster.
- [ ] `real(16)` arithmetic on 128 bits, products of small matrices without temporary arrays, memory for temporary arrays taken without a call.
- [x] Short procedures of other files copied to the place of the call. Long ones with a single call, within a file.
- [ ] The driver as a procedure: tables in, machine code out, messages as data, no process for each file.
- [ ] fo keeps the code of all modules in memory and ffc copies procedures [across modules](DESIGN.md#copies-across-modules).
- [ ] Private procedures whose calls are all copied are not written.
- [ ] Translation to memory with the same interface.

## Tests

- One edit and its tests take about 5 s.
- A test compares output with gfortran or with the standard. A new test fails without the change.
- The IR text allows tests of the front half without output and of the output without source.
- The programs in `test/programs` of FortFront are the collection for the language. `fo test programs` runs them all and fails for a wrong result.
- Randomly generated programs run on both output paths and are compared.

## Ownership

| Project | Task |
|---|---|
| FortFront | meaning of the source, with rules generated by fortgram, all checks, typed tree. Also used by fortcheck, fortfmt, fo and fortad |
| ffc | compiler and language F1, front ends, commands |
| [fortback](https://github.com/lazy-fortran/fortback) | IR, outputs, optimiser |
| fortrt | runtime library, also for programs of other compilers, and the C library for C programs of ffc |
| [fortcheck](https://github.com/lazy-fortran/fortcheck) | safety and contracts, file of proven places |
| LIRIC | fast execution of LLVM IR, optional |
| fo, fx | building, testing, stored results |
| FortOS | kernel and system |
| [fortseed](https://github.com/lazy-fortran/fortseed) | chain from machine code up to F0 |
| [standard](https://github.com/lazy-fortran/standard) | Lazy Fortran |

A defect is repaired in the project that causes it.
