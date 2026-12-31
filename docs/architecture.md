# Architecture of ffc compared with other compilers

ffc has the structure of the textbooks: front end (FortFront), intermediate representation (IR), optimiser and machine code (fortback). It differs in the number of
representations, in their memory layout and in the absence of LLVM. Measurements are from 31 December 2026.

- **Time to compile:** 40,000 lines of short generated procedures take 0.30 s with full optimisation, with gfortran `-O0` 2.8 s and `-O3` 9.0 s. 40,000 lines of real source take 2.6 s,
  with gfortran 4.0 s and 24.5 s, but ffc uses 8 cores for that.
- **Speed of programs:** 1.22 times the cycles of gfortran `-O3` over 32 programs, between ifx (1.19) and Flang (1.26).
- **Size:** 94,000 lines from source text to machine code, without the runtime library.
- **Losses:** interpreters start a small program sooner. `-fsyntax-only` does not stop after the checks. On macOS 57 % of the processor time goes to finding the addresses of variables that each thread has for itself.

## Structure

A pass is one step that reads and changes the whole code of a procedure. SSA form (static single assignment) gives each value one definition, so a pass sees at once where a value comes from.

```text
source text
  | FortFront    tokens -> tree -> names, types, checks
  v
typed tree
  | ffc          one procedure for each construct of the language
  v
IR               about 60 operations on a stack
  | fortback     SSA form -> passes -> registers -> machine code, in up to 8 threads
  v
object file      linked with fortrt, the runtime library in Fortran
```

The [documentation of fortback](https://github.com/lazy-fortran/fortback/blob/main/docs/optimiser.md) lists the passes.

| Compiler | Representations between tree and machine code | Optimiser | Written in |
|---|---|---|---|
| ffc | stack IR, SSA values | own, one level for all options | Fortran |
| gfortran | GIMPLE (SSA), RTL [1] | GCC | C++, C |
| Flang | HLFIR, FIR, LLVM dialect of MLIR, LLVM IR, machine IR [2, 3] | MLIR and LLVM | C++ |
| LFortran | ASR (typed tree) with passes, LLVM IR [4] | own passes and LLVM | C++ |
| Open64 | WHIRL in five levels, from very high to very low [5] | loops, whole program, SSA, code generator | C++, C |
| Go | own tree, SSA [6] | own | Go |
| rustc | HIR, THIR, MIR, LLVM IR [7] | MIR passes and LLVM | Rust |
| Julia | typed code for each combination of argument types, LLVM IR [8] | own inference and LLVM | Julia, C++ |
| QBE | one SSA language [9] | own, aims at 70 % of the speed of large compilers with 10 % of the code | C |

### Common ground

| Idea | Also in |
|---|---|
| one back end behind several front ends (Fortran and C) | GCC, LLVM, Open64 |
| typed tree, checked completely before the translation begins | ASR of LFortran |
| stack operations with nested blocks, loops and conditions | WebAssembly [10] |
| optimisation on SSA form | GCC, LLVM, Go, WOPT of Open64 |
| registers for the values that are used most | the priorities of Chow and Hennessy [11] |
| compiler written in its own language | Go, Rust, Oberon |

### Differences

| ffc | Usual | Effect |
|---|---|---|
| two representations behind the tree | up to five, in Go and QBE one | each conversion costs a pass over the whole program |
| arrays of numbers, one for each property, kept from one procedure to the next | objects with pointers, allocated one by one | fewer cache misses expected, not measured for ffc. V8 halved its compile time when it gave up a graph of nodes, which had three times as many [12] |
| the same fixed sequence of passes for `-O0` to `-O3` | levels, some passes repeated until nothing changes | repetition costs time: LLVM compiles 4 to 5 % faster since its pass InstCombine runs only once [13] |
| machine code of a file written directly | GCC writes assembly text for an assembler | no second parser |
| procedures optimised in parallel | one thread per file in GCC, Clang, rustc without its code generation | 40,000 lines of FortFront: 16 s of processor time in 2.6 s |
| builds from [107 bytes](https://github.com/lazy-fortran/fortseed) of machine code | an earlier binary of itself or a C++ compiler | every step can be read |

| Lines of source, with comments | |
|---|---:|
| ffc: FortFront, translation to the IR, command, fortback | 94,000 |
| Front end of gfortran | 267,000 |
| Optimiser and other common parts of GCC | 1,430,000 |
| Parts of GCC only for x86-64 and ARM64 | 441,000 |
| LFortran without LLVM | 726,000 |

The difference is partly missing function: GCC covers dozens of processors and many more optimisations.

## History

| Year | System | Idea | In ffc |
|---|---|---|---|
| 1957 | FORTRAN I, IBM 704, 23,500 instructions, 18 person-years [14] | optimise so well that nobody misses assembly. The first stages assume any number of index registers, a later one maps them to the three of the machine [15] | the same division: values first, registers last |
| 1970s to 1995 | Pascal, Modula-2, Oberon of Wirth | single pass or front and back end around one tree [16]. Omit what is not essential [17]. An optimisation has to pay for itself in the time in which the compiler compiles itself [18] | the closest relative in spirit. Self-translation is a test, the rule of Wirth is not enforced |
| 1983 | Turbo Pascal | one pass in assembly language, everything in memory [19] | no intermediate files between front end and machine code |
| 1984 | Smalltalk-80, Self from 1989 | translation while the program runs, versions for observed types [20] | planned as [versions](../DESIGN.md#specialised-versions) |
| 1986 | CFT77 of Cray | several passes, vectors and scalar optimisation on by default [21]. Early versions compiled 4 to 10 times slower than the older CFT, much of it in global register assignment [22] | vector loops by default, a cheap register pass |
| 1994 to 2011 | MIPSpro of SGI, from 2000 as Open64 | one IR that is lowered step by step, loops optimised at the high level, scalars at the low one. The Fortran front end came from Cray [5] | array expressions become one loop before the IR, the rest happens on SSA values |
| 2004 | LLVM | one SSA language for all stages and front ends [23] | the same idea, without the generality |
| 2020 | MLIR | many IRs in one framework [3] | the opposite choice |

In 2005 Cray made vectors and parallel streams the default again and warned that the levels above can increase the compile time dramatically [24].
The gain of new optimisations is small in general: Proebsting estimates a doubling of speed in 18 years [25], a comparison of LLVM 2.7 with LLVM 11 gives about 50 years [26].
This suggests that few passes give most of the speed.

## Time to compile

![Time to compile 40,000 lines](figures/compile_time.svg)

*2,000 procedures with two loops each, the same in all languages, to an object file. Least wall time of three runs on an Apple M3 Ultra. L: Ryzen 9 5950X with other work running, where ffc took 0.44 s and Go 0.46 s.
ffc and Go use several cores (1.0 s and 1.4 s of processor time). LFortran with `--separate-compilation`, because it otherwise delays the machine code until the link.*

Real source has longer procedures. FortFront with 40,000 lines in one file:

| M3 Ultra | Wall time | Processor time |
|---|---:|---:|
| ffc `-O3` | 2.6 s | 16.0 s |
| gfortran `-O0` | 4.0 s | 3.9 s |
| Flang `-O0` | 7.7 s | 15.1 s |
| Flang `-O3` | 15.9 s | 26.1 s |
| gfortran `-O3` | 24.5 s | 24.3 s |

ffc spends more than 90 % of this time in the optimiser and less than 10 % in the front end and the translation to the IR.

## Speed of programs

Geometric mean over the 32 programs of [fortsuite](https://github.com/lazy-fortran/fortsuite), cycles divided by those of gfortran. Ryzen 9 5950X, `-O3`, x86-64-v3, no change of the order of
real operations.

| | ifx 2026.0 | gfortran 16.2 | ffc | Flang 23.1 | nvfortran 26.11 |
|---|---:|---:|---:|---:|---:|
| Ratio | 1.19 | 1 | 1.22 | 1.26 | 1.43 |
| Programs faster than gfortran (one program fails with ifx) | 7 of 31 | | 6 of 32 | 10 of 32 | 9 of 32 |
| Mean time to build one | 227 ms | 241 ms | 71 ms | 336 ms | 291 ms |

ffc is furthest behind gfortran in lattice flow (2.2), search tree (1.7) and LU decomposition with pivots (1.7).

### Compilers at run time and interpreters

A just-in-time compiler (JIT) translates while the program runs. It knows types and values that ffc does not see, but its own time counts.

| System | Method |
|---|---|
| Julia | LLVM, one version for each combination of argument types, at the first call [8] |
| V8 (JavaScript) | interpreter and three compilers. Each one compiles about 10 times slower than the one before and gives faster code [27] |
| CPython | interpreter. Its experimental JIT copies prepared machine code and fills in the gaps, about as fast as the interpreter so far [28] |
| Ruby | interpreter. YJIT compiles blocks for the types it has seen, 15 to 19 % faster on larger programs [29] |
| copy-and-patch | prepared pieces of machine code, 100 times faster to produce than with LLVM `-O0` and 14 % faster code [30] |
| TPDE | one analysis and one pass over SSA code, 8 to 24 times faster than LLVM `-O0` with equal code [31] |
| Cranelift | small optimising back end for WebAssembly and Rust, 10 times faster than LLVM, code 14 % slower [32] |

Two programs, processor time in seconds including start and translation, Ryzen 9 5950X. *Orbit*: 50 million dependent steps of a particle in a magnetic field. *Grid*: 2,000 sweeps of a
five-point average over 1000 × 1000 numbers.

| | Orbit | Grid |
|---|---:|---:|
| ffc | 0.51 | 0.61 |
| gfortran, Flang | 0.50, 0.47 | 0.56, 0.60 |
| LFortran `--fast`, which reorders real operations | 0.40 | 0.54 |
| GCC, Clang (C) | 0.48, 0.48 | 0.59, 0.58 |
| Rust | 0.56 | 0.77 |
| Go | 0.57 | 1.49 |
| Julia | 0.75 | 0.96 |
| Java | 0.71 | 1.51 |
| JavaScript (Node) | 0.58 | 2.97 |
| LuaJIT | 0.55 | 1.46 |
| TinyCC | 1.02 | 6.95 |
| Python, Ruby (interpreted) | 12.7, 12.2 | |

Python and Ruby ran a tenth of the steps, scaled by 10. The orbit is one chain of dependent steps that leaves little to optimise, and most compilers lie between 0.47 and 0.58 s. The grid needs vector instructions, so the times differ more.

### From edit to output

| Time in ms, Ryzen 9 5950X | One line that prints `hello` | Reading 40,000 lines |
|---|---:|---:|
| Lua, LuaJIT | 1, 2 | 15, 12 |
| TinyCC, run in memory | 3 | 26 |
| Python | 11 | 203 |
| LFortran, run in memory | 21 | |
| Node | 24 | 34, procedures only when called |
| `go run` | 34 | 457 |
| Ruby | 37 | 41 |
| **ffc, with link** | **43** | **437, optimised** |
| gfortran, with link | 42 | 3,126 |
| Julia | 131 | 2,960 |

Reading means bytecode for the interpreters and machine code for the others. The programs have the same content and 28,000 to 44,000 lines. For a small program, half of the time of ffc is the linker of
the system. ffc is faster than Julia in both cases. Against the interpreters it loses up to 0.04 s for the small program and 0.42 s for the large one,
and gains this back while the program calculates: Python needs 12.7 s for the orbit, ffc 0.51 s.

## Checkers

A linter applies rules to the source. Many linters are fast because they do not determine types.

| 40,000 lines, Ryzen 9 5950X | Time | Checks |
|---|---:|---|
| `go vet` | 0.04 s | types and some rules |
| Ruff (Python) | 0.06 s | style, names, no types [33] |
| `clang -fsyntax-only` (C) | 0.13 s | types |
| [fortcheck](https://github.com/lazy-fortran/fortcheck) | 0.23 s | types, bounds, memory, data races |
| `ffc -fsyntax-only` | 0.30 s | types and rules of the standard, then also the optimiser |
| **ffc `-O3`** | **0.44 s** | **the same, with an object file** |
| `gfortran -fsyntax-only` | 0.57 s | types and rules of the standard |
| mypy (Python) | 1.8 s | types |
| `flang -fsyntax-only` | 2.1 s | types and rules of the standard |
| rustc without machine code | 2.7 s | types, ownership |
| [fluff](https://github.com/lazy-fortran/fluff) | 59 s | style rules for Fortran |

ffc compiles faster than gfortran, Flang, rustc and mypy check. `go vet`, Ruff, Clang and fortcheck are faster.

## Room for improvement

In the order of gain for the work:

| Loss | Evidence | Step |
|---|---|---|
| variables of each thread on macOS | 57 % of the processor time finds their addresses | a record as argument instead of `threadprivate`. At most a factor of 2.3 |
| `-fsyntax-only` also optimises | 0.30 s of the 0.44 s for an object file. fortcheck needs 0.23 s for more checks | stop behind FortFront |
| all code gets all passes | 90 % of the time in the optimiser, TinyCC translates the same in C 17 times faster on the Ryzen | a fast mode for development, as TPDE [31]: one pass over the code that chooses registers while it writes the instructions |
| linker | half of the 43 ms for a small program | write the executable directly, step L5 of the [plan](../PLAN.md) |
| unchanged procedures are translated again | rustc keeps results of its queries [7] | results by hash, step L7 |
| slow programs | lattice flow 2.2, search tree 1.7 times the cycles of gfortran | order of nested loops as in Open64, conditional loads |
| types and sizes known only at run time | versions gave Self a factor of 1.5 over its predecessor [20] | copies of a procedure for certain types and sizes, step L11 |
| knowledge of the programmer | Knuth in 1974: the compiler has to be in a dialogue with the programmer about properties of the data [34] | [facts](../DESIGN.md#facts) from the language, contracts and the proofs of fortcheck, so far only designed |

Limits against the other Fortran compilers: an OpenMP task runs at once in the thread that creates it, coarray programs run with one image, the command writes no code for GPUs, and the
only processors are x86-64 and ARM64.

## Reproduction

The generated sources have for each procedure a loop with a condition and a sum, and a loop in which each element depends on the one before. The table of programs comes from `benchmark` in
[fortsuite](https://github.com/lazy-fortran/fortsuite/blob/main/docs/benchmark.md) with 7 runs. Versions: gfortran and GCC 16.2, Flang and Clang 23.1, LFortran 0.71, ifx 2026.0, nvfortran 26.11, Go 1.26, rustc 1.93 (macOS) and
1.100 (Linux), Julia 1.13, Node 26, Python 3.14.

## References

1. GCC Internals, [Passes and Files of the Compiler](https://gcc.gnu.org/onlinedocs/gccint/Passes.html).
2. LLVM project, [High-Level Fortran IR](https://flang.llvm.org/docs/HighLevelFIR.html).
3. C. Lattner et al., [MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054), 2020.
4. LFortran, [Design](https://docs.lfortran.org/en/design/).
5. Y. Sui, [Open64 Introduction](https://cgi.cse.unsw.edu.au/~ysui/Researchfile/open64.pdf), 2010. History: Wikipedia, [Open64](https://en.wikipedia.org/wiki/Open64).
6. The Go project, [Introduction to the Go compiler](https://github.com/golang/go/blob/master/src/cmd/compile/README.md).
7. Rust Compiler Development Guide, [Overview of the compiler](https://rustc-dev-guide.rust-lang.org/overview.html).
8. The Julia manual, [Eval of Julia code](https://docs.julialang.org/en/v1/devdocs/eval/). Idea: J. Bezanson et al., [Julia: A Fresh Approach to Numerical Computing](https://arxiv.org/abs/1411.1607).
9. [QBE](https://c9x.me/compile/), a compiler back end.
10. [WebAssembly specification](https://webassembly.github.io/spec/core/intro/overview.html), overview.
11. F. Chow, J. Hennessy, [The Priority-Based Coloring Approach to Register Allocation](https://dl.acm.org/doi/10.1145/88616.88621), 1990 (abstract). The faster linear scan loses at most 12 % on most programs: M. Poletto, V. Sarkar,
    [Linear Scan Register Allocation](https://web.cs.ucla.edu/~palsberg/course/cs132/linearscan.pdf), 1999.
12. V8 project, [Land ahoy: leaving the Sea of Nodes](https://v8.dev/blog/leaving-the-sea-of-nodes).
13. N. Popov, [This year in LLVM (2023)](https://www.npopov.com/2024/01/01/This-year-in-LLVM-2023.html).
14. D. Padua, [The Fortran I Compiler](https://web.stanford.edu/class/archive/cs/cs339/cs339.2002/fortran.pdf), 2000.
15. J. Backus, [The History of FORTRAN I, II, and III](https://softwarepreservation.computerhistory.org/FORTRAN/paper/p25-backus.pdf), 1978.
16. N. Wirth, [Compiler Construction](http://pascal.hansotten.com/uploads/oberonpi/Oberon%20compiler%20internals.pdf), introduction.
17. N. Wirth, [A Plea for Lean Software](https://berthub.eu/articles/LeanSoftware_text.pdf), 1995.
18. Rule of Wirth as told by M. Franz, quoted in a [discussion on Hacker News](https://news.ycombinator.com/item?id=13805834), 2017.
19. Wikipedia, [Turbo Pascal](https://en.wikipedia.org/wiki/Turbo_Pascal).
20. U. Hölzle, [Adaptive Optimization for Self](https://bibliography.selflanguage.org/_static/urs-thesis.pdf), 1994 (abstract).
21. Cray Research, [CFT77](https://s3data.computerhistory.org/brochures/cray.cft77.1986.102646186.pdf), brochure of 1986.
22. Cray User Group, [Proceedings Fall 1985](https://bitsavers.org/pdf/cray/users_group/Cray_Users_Group_Fall85.pdf), questions on CFT77, p. 48.
23. C. Lattner, V. Adve, [LLVM: A Compilation Framework for Lifelong Program Analysis & Transformation](https://llvm.org/pubs/2004-01-30-CGO-LLVM.html), 2004 (abstract).
24. T. Greyzck, [X1 Tuning for Performance Using Compilation Options](https://cug.org/5-publications/proceedings_attendee_lists/2005CD/S05_Proceedings/pages/Authors/Greyzck-051705/Greyzck_050517_paper.pdf), Cray User Group 2005.
25. T. Proebsting's law, quoted by D. J. Bernstein, [Clang vs. Clang](https://blog.cr.yp.to/20240803-clang.html), 2024, who criticises how it is measured.
26. A. Kapoulkine, [On Proebsting's Law](https://zeux.io/2022/01/08/on-proebstings-law/), 2022.
27. V8 project, [Maglev](https://v8.dev/blog/maglev), 2023.
28. [PEP 744, JIT Compilation](https://peps.python.org/pep-0744/).
29. M. Chevalier-Boisvert et al., [YJIT: A Basic Block Versioning JIT Compiler for CRuby](https://2021.splashcon.org/details/vmil-2021-papers/1/YJIT-A-Basic-Block-Versioning-JIT-Compiler-for-CRuby), 2021 (abstract).
30. H. Xu, F. Kjolstad, [Copy-and-Patch Compilation](https://arxiv.org/abs/2011.13127), 2021 (abstract).
31. T. Schwarz, T. Kamm, A. Engelke, [TPDE: A Fast Adaptable Compiler Back-End Framework](https://arxiv.org/abs/2505.22610), 2025 (abstract).
32. [Cranelift](https://cranelift.dev/).
33. [Ruff](https://docs.astral.sh/ruff/).
34. D. Knuth, quoted in [comp.compilers 26-10-010](https://compilers.iecc.com/comparch/article/26-10-010), Usenet, October 2026.
