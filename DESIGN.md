# Design of ffc

ffc is to compile all of Fortran 2023 and Lazy Fortran, the variant with inferred declarations of this organisation, as completely as Flang and LFortran,
with small source that a person can check. It is also the last step of the
[compiler chain of FortOS](https://github.com/lazy-fortran/fortos/blob/main/design/CHAIN.md), which starts from
machine code and contains no C. [PLAN.md](PLAN.md) gives the order of work. This is the target. The
present `src/` is replaced by it.

## Reason for a new source

Code lines without comments and blank lines, December 2026:

| Compiler | Lines | Coverage |
|---|---|---|
| ffc and FortFront | 144,000 + 134,000 | 35 % of all programs in LFortran's tests and 27 % in gfortran's, 40 % and 45 % of those in scope |
| gfortran, Fortran part without OpenMP | 187,000 | reference |
| gfortran runtime library | 40,000 | reference |
| LFortran | 392,000 | several code generators |

ffc has the size of a complete compiler and correctly translates less than half of the programs in scope. Four decisions cause this
and appear in nearly every file, so they cannot be repaired in one place:

| Present | Consequence | New |
|---|---|---|
| machine operations are sent to the code generator [LIRIC](https://github.com/lazy-fortran/liric), written in C, while the tree is read | no step sees a whole statement. Each combination of construct and type has its own path | intermediate representation between tree and output |
| type is part of the procedure name (`lower_i32_expression`, `lower_f64_expression`, ...) | five to seven versions of the same procedure | type is a value in the record of an expression |
| tree of classes, 1,900 places with `select type` | every query repeats the search for the kind of a node | records in arrays with a `kind` |
| checks and types partly in FortFront, partly in 8,400 lines of `reject` files in ffc | work done twice, wrong rejections | FortFront checks everything, ffc receives only valid programs |

In addition, 37 % of the lines of ffc belong to blocks of eight lines that occur again with
other names or numbers, and 44,000 of its 163,000 lines, comments included, are interface blocks.

The static safety analysis in FortFront, 10,000 lines, is recent, in use through fo and is kept.

## Structure

```text
source
  | FortFront: tokens -> tree -> names, types, checks, inference
  v
typed tree           every conversion, bound and called procedure is explicit
  | ffc: one procedure for each construct
  v
intermediate representation (IR)
  |            |              |
  v            v              v
machine code   LLVM IR text   WebAssembly
```

| Output | Written by | Purpose |
|---|---|---|
| machine code for x86-64, later AArch64 and RISC-V, with executable file | ffc itself | FortOS, fast builds during development, no other program needed |
| LLVM IR as text | ffc itself, one file | read by LLVM for optimised code, GPUs and all its processors, and by LIRIC for fast builds and immediate execution |
| WebAssembly | ffc itself | browser, without Emscripten. LLVM as second path |

LLVM IR text is the only connection to foreign code generators. ffc starts them as programs and
links neither. The 10,000 lines of bindings to LIRIC disappear. A first test
in December 2026: the same file with a loop and `printf` ran correctly through LLVM 23
(vector instructions in the loop) and through LIRIC, and LLVM translated it to WebAssembly. The text format changes between LLVM versions, so ffc names the versions it supports.

LIRIC stays a project of its own with LFortran as second user. ffc must be complete without it.

## Intermediate representation

[compiler/IR.md](compiler/IR.md) describes what exists.

- Types: `i8` to `i64`, `u8` to `u64`, `f32`, `f64`, later `f128`. Complex numbers and strings are pairs.
- About 60 operations for a stack of values. Each has a type field, so there is one `add` and not one per type.
- Structured control: `block`, `loop`, `if`, and a jump out of a block, as in WebAssembly. Labels and jumps exist for `goto` and
  `switch` of C. The output for WebAssembly converts them to a loop with a selector.
- Loops and addresses carry what the source guarantees in each case: independent iterations (`do concurrent`, array
  expressions), arguments that do not overlap because one is changed and none is `target` or `pointer`,
  contiguous memory. LLVM receives this as attributes.
- A readable text form is written and read again, for tests of each half.
- It contains nothing that only Fortran can produce. A later [C mode](https://github.com/lazy-fortran/fortos/blob/main/design/C.md)
  uses it as a second front end. Volatile and atomic access, assembly in the source and jumps to computed
  addresses are added only when a program needs them.

ffc performs the optimisations that need Fortran knowledge: elementwise expressions in one loop,
no temporary array unless source and target overlap, calls with known interface. Everything
else is left to LLVM. The own machine code output only assigns registers and is not an
optimising compiler.

## One mechanism for each difficult area

| Area | Mechanism |
|---|---|
| arrays | the array descriptor of the Fortran standard for C (`ISO_Fortran_binding.h`) for every array that needs one. The type of a class object follows after the standard part. An elementwise expression is a function from index to value, evaluated in one loop nest. `matmul`, `reshape`, reductions and array functions deliver a temporary array |
| strings | address and length |
| input and output | `begin`, one call per item, `end`. Formats are interpreted in the runtime library, not translated |
| generic procedures, classes | resolved in FortFront to a direct call or to a table of procedures |
| parameterised types | kinds resolved in FortFront, lengths stored in the object, positions computed when the program runs |
| memory of allocatables | one list of things to free per scope |
| modules | interface file as text, compatible between ffc versions by a version number |
| parallel images | calls of the common interface for coarray libraries (PRIF), which Flang uses too |
| OpenMP, `do concurrent`, GPU | parallel region in the IR. Threads and devices through LLVM, OpenMP threads through its runtime library |

## Runtime library

In Fortran, compiled by ffc. It needs a small set of operations from the system: files, memory,
time, arguments, environment, starting a program, exit. Three small modules supply them: Linux system calls,
the C library (macOS, Windows, programs that also contain C), and FortOS handles. Programs use the
[system interface](https://github.com/lazy-fortran/fortstd/blob/main/SYSTEM.md) of fortstd for everything beyond standard Fortran. On Linux without the C library, the runtime library
supplies the C functions that this interface lists. Number output is
computed with integer arithmetic and correctly rounded. Mathematical functions and numbers with 128 bits are part of the library, also
in Fortran. Where the C library is present, its functions can be used. `ffc_runtime.c` is deleted.

Executables for Linux are static and need no linker. If object files or libraries in C are
linked, the system linker is called.

## Core and full compiler

ffc and FortFront are written in [Core](https://github.com/lazy-fortran/standard/blob/main/docs/core.md),
a subset of Fortran 2008 without classes, pointers, reals and strings of variable length. ffc never
calculates with real numbers itself: constants are computed with integers.

| List | Content | Size target |
|---|---|---|
| `core.txt` | front end and translation for Core, features of the kernel (`bind(c)`, `volatile`, small integers, C pointers), machine code for x86-64, assembler for the language of the chain, executable file | 30,000 code lines |
| `full.txt` | everything else | 120,000 code lines including the core |

A later third list, `c.txt`, adds the [C mode](https://github.com/lazy-fortran/fortos/blob/main/design/C.md) with at most 20,000 lines of its own.

| Part | Written in | Reason |
|---|---|---|
| every file of ffc and FortFront, in all three lists | Core | F1 or the core compiler has to translate it. One style for all files |
| runtime library | Core where possible, Fortran 2018 where the feature itself is implemented, such as `bind(c)`, real numbers and descriptors | translated by the full compiler, never needed by the chain |
| fo, dat, FortShell and other programs | Fortran 2023 | users of ffc, not part of it |

Core is ordinary Fortran 2008. Each file compiles without a warning with gfortran as Fortran 2008, 2018 and 2023, and with Flang and LFortran, tested with every
change. A feature enters Core only if it shortens ffc by more lines than it adds to F1.

These are lists of files of the same source. Where the core lacks something, a file of the same
name reports it. The core compiler builds the full one.

The full size is a goal without proof: about half of gfortran's front end and library. It is checked after
arrays and input/output are complete, the two largest areas.

## Safety

[Safe Fortran](https://github.com/lazy-fortran/fortfront/blob/main/docs/architecture/SAFETY_ANALYSIS.md) is a static analysis in
FortFront for allocation, initialisation, bounds, aliasing, pointers and data races. It works with every compiler. ffc
adds two things: a check at run time where the analysis cannot decide, and no check where it has a proof. It
can reject code whose safety is neither proved nor checked.

## Parity

Compared with the current releases of gfortran, Flang and LFortran:

| Property | Condition |
|---|---|
| language | at least as many correct results as the better of Flang and LFortran in the test collections of gfortran, LFortran and Flang, and all invalid programs rejected that both reject |
| programs | LAPACK, FFTW interface, fpm, stdlib, our own codes give the reference results |
| speed of programs | with LLVM, geometric mean over a public benchmark set at most 1.1 times the time of Flang `-O3` |
| speed of the compiler | without LLVM, faster than LFortran's fastest path |
| WebAssembly | FortUI and FortShell run in the browser, now built with LFortran |
| parallel | OpenMP and `do concurrent` on threads and NVIDIA GPUs, images |
| use | errors with place and reason, debug information, `--json` |

Unlike the others, ffc translates the whole language without any C or C++ program and can be built from machine code.
Optimised code, GPUs and OpenMP need LLVM. Several images need a library for PRIF.
