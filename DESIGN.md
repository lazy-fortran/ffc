# Design of ffc

ffc is to compile all of Fortran 2023 and Lazy Fortran, the variant with inferred declarations of this organisation, as completely as Flang and LFortran,
with small source that a person can check. It is also the last step of the
[compiler chain of FortOS](https://github.com/lazy-fortran/fortseed), which starts from
machine code and contains no C. [PLAN.md](PLAN.md) gives the order of work. This is the target, and [the comparison with other compilers](docs/architecture.md) measures the present state. The [design of the toolchain](https://github.com/lazy-fortran/.github/blob/main/TOOLCHAIN.md)
gives the borders to the other projects.

## Principles

- First correct, then fast. A part is optimised after it works, and only where a measurement shows the time.
- One procedure for each construct. Type, kind and rank are values in records and never part of a name.
- Records in arrays with a `kind`, no classes.
- An intermediate representation separates the languages from the outputs. Each half is tested alone.
- FortFront checks everything. ffc receives only valid programs.
- Everything is Fortran: compiler, runtime library and tools.
- What can be generated from the rules of the language is generated.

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
| machine code for x86-64 and ARM64, later RISC-V, with executable file | ffc itself | FortOS, fast builds during development, no other program needed |
| LLVM IR as text, planned | ffc itself, one file | read by LLVM for the last part of the speed, GPUs and all its processors, also by [LIRIC](https://github.com/krystophny/liric) |
| WebAssembly | ffc itself | browser, without Emscripten. LLVM as second path |

LLVM IR text is the only connection to foreign code generators. ffc starts them as programs and
links neither. A first test
in December 2026: the same file with a loop and `printf` ran correctly through LLVM 23
(vector instructions in the loop) and through LIRIC, and LLVM translated it to WebAssembly. The text format changes between LLVM versions, so ffc names the versions it supports.

LIRIC stays a project of its own with LFortran as second user. ffc must be complete without it. It is a third judge in tests.

| Folder of `src/` | Task | Uses |
|---|---|---|
| `c/`, `fortran/` | a language to the IR | FortFront, IR |
| [fortback](https://github.com/lazy-fortran/fortback) | IR to every output | IR only |

The back end is pinned at a fixed commit and has its own tests. ffc produces the IR and consumes the outputs.

**Unit of work.** A procedure is translated alone once the module interfaces it uses are known. ffc keeps the result under the hash of its tree, these interfaces and the options.
Files are the task of fo, procedures that of ffc.

## One library, three ways in

ffc is a library. The command `ffc`, fo and fortgen call the same procedures in their own process. No earlier interface is kept for its own sake.

```text
Fortran text ---- FortFront --+
tree that fo has read --------+-- ffc --+
formulas of fortgen --- building calls -+-- fortback -- x86-64, ARM, GPUs
```

| Caller | Hands over | Saves |
|---|---|---|
| `ffc`, other programs | text in memory or a file | |
| fo | the tables of FortFront | reading and parsing a second time, a process for each file |
| fortgen, fortsym | calls such as `add`, `multiply`, `call_function`, `end_kernel` | text of long formulas. Constants stay exact, and which values are independent or need only 32 bits is said and not guessed |

Fortran text stays the reference: fortgen writes it for Git and for other compilers, and a test compares the results of both ways.
The building calls are the interface and not the form of the IR, so the IR can change without its callers.

**Data.** Every stage reads tables and writes tables. Nothing else passes between them.

| Table | Written by | Read by |
|---|---|---|
| source: bytes, tokens, statements | FortFront | messages, places for the debugger |
| program: nodes, symbols, types | FortFront | ffc |
| code: operations, constants | ffc, building calls | fortback |
| result: bytes, places to fill in, names | fortback | linker, memory of a running program |

- A table is a set of columns, one array for each property. A pass touches only the columns it needs. References are numbers of 32 bits and never addresses.
- So a table can be written to a file, read again and handed to another caller as it is.
- The work arrays of a stage belong to that stage, keep their memory from one procedure to the next, and start with length 0. A second call
  in the same process gives the same bytes as a first one in a new process.
- The runtime library is a program table and a finished machine code that are read once for each process.

**Mistakes are data.** A mistake becomes a row in the table of messages: place, kind, text. The procedure that finds it returns, and its callers
stop at the next statement. Only the command turns rows into text and a status. One run then finds all mistakes. Today each one ends the program,
and the command starts it again for the next.

**Finished programs.** ffc joins its machine code with the runtime library, which is linked in advance, and writes the executable file itself. The linker of the
system is called for foreign object files and libraries. Code for the running process and for graphics processors goes to memory.

**Other compilers.** Every tool of the stack works with other compilers through Fortran text, object files and the usual options. ffc builds foreign projects, and
gfortran, Flang and others build ours. What the integrated way adds is speed and earlier messages, never a different result. A program that only the integrated
way translates is a defect.

### Facts

What one stage knows, the next one receives. A fact is a row in a table: about which value, array, loop or procedure, which kind, and where it comes from.

| Fact | Known to | Use |
|---|---|---|
| no shared memory, independent iterations, contiguous, pure | language, FortFront | vectors, order of memory access, equal calls once |
| range of a number, index inside its array | declarations, loops, fortcheck | no check, 32 bits instead of 64 |
| equal shapes, constant sizes | interfaces, calls | one loop, unrolled small arrays |
| no NaN, sign, symmetry, needed accuracy | fortsym, contracts | shorter formulas, 32-bit numbers |
| all types that extend a class, all callers of a procedure | fo, which sees the whole program | direct calls, unused procedures left out |
| how often a branch or loop runs | an earlier run | order of code, unrolling |

| Origin | Handling |
|---|---|
| proven by the language, FortFront or fortcheck | used, no check |
| stated by a caller, a contract or fortgen | checked once in front of the loop or procedure, then used. Not checked only where the source says `unsafe` with a reason |
| observed in an earlier run | chooses between versions, never assumed |

**Safe by default.** A mistake stops the program with its place. The facts make this cheap: a proven check disappears, and one check in front of a loop replaces one
in each iteration. A check may stop the program earlier only if nothing visible happens in between.

### Polymorphism

A table of procedures is one way to store an open choice and not a rule of the language. ffc uses it only where nothing better is known:

| Known before the program runs | Code |
|---|---|
| the exact type: `type(t)`, just allocated, inside `type is` | direct call, copied to its place if small |
| the whole program, one type implements the procedure | direct call |
| the whole program or file, up to 4 implementations | comparison with each, direct calls. The table serves unknown types |
| the object does not change in the loop | the comparison moves in front of the loop, with one loop for each type |
| array of `class`, one type for all elements | one comparison for the array |
| array of objects with a type each | comparison for each element. The branch predictor learns patterns that repeat |
| many implementations, or code that is loaded later | table |

The same holds for procedure arguments, for `if (option)` and for checks. All become conditions, and one pass moves conditions that are fixed during a loop in front of it.

One billion calls that halve a number in an object, Ryzen 9 5950X, December 2026:

| Compiler | Seconds | Loop |
|---|---:|---|
| g++ 16 | 0.71 | comparison with 3 types, body copied, value in a register |
| .NET 11 | 3.8 | type observed while running, comparison in front of the loop, value written in each iteration |
| clang 23, flang 23, gfortran 16, rustc 1.100, ffc | 2.8 to 3.1 | call through the table |
| Julia 1.13, Numba 0.68 | 1.4, 1.2 | version for the type, value in a register |

So the gain of a factor of 4 comes from the register, and the copied body makes it possible. Neither needs translation at run time.

### Specialised versions

- `class` arguments, procedure arguments, templates, kinds, constant sizes and options such as `if (inverse)` can be parameters of a version, as Julia makes one
  [for the types of the arguments](https://docs.julialang.org/en/v1/manual/performance-tips/).
- Equal versions exist once, under the hash of tree, facts and processor. A version is made only where the estimated gain in cycles exceeds a limit, and the
  size of all versions is limited, because every version costs time to translate and cache.

### Copies across modules

A call between modules costs more than the jump: the caller does not know constants, extents and layouts, and keeps its values in memory. Module files
therefore carry the code of short procedures, and a caller in another file copies them.

With fo and `--release` the limit on length falls, because the code of all modules is in the memory of one process:

- Calls are counted over the whole program. A procedure with one call is copied there, and its own code is not written unless its address is taken or a foreign object needs it.
- Constant arguments, extents and the layout of arrays are followed through calls into other files.
- fo orders the modules by their `use` statements. The code of a module is ready before its callers are optimised, and independent modules are optimised in parallel.
- fo stores with each object the hashes of the code it contains copies of. A changed body translates its own module and the objects with a copy of it. Other callers stay as they are as long as the interface does.
- Counts over the whole program are part of that record: a second call of a procedure translates the object that held the only copy.

Without `--release` a file depends only on the interfaces of others, so an edit translates one file. The command `ffc` on single files copies short procedures
from module files as before. Both ways give the same results under the same rules for floating-point numbers.

### Translation while a program runs

The same library, linked to a running program, translates to memory. The interpreter mode of ffc, FortShell, kernels of fortgen and reloaded procedures in fo use it.

- Input is a tree, building calls or the stored tree of a procedure in the program. Values that only the running program knows, such as sizes,
  options and the processor, become facts for a new version.
- A small routine of the program and code created later are combined by translating both together from their stored trees. So the call between them disappears.
- A call goes through one entry per procedure. Exchanging a procedure writes this entry. Code that contains a copy of it is listed with the copy and exchanged as well.
- The first version comes from the development way within a millisecond. The optimised one is made by another thread and only for what runs often.
- For real-time use, `prepare` translates in advance, and a prepared call never translates, allocates or waits.
- Memory is writable or executable, never both. FortOS gives a program this right only if it asks for it. Programs that never translate do not contain the library.

### Time to translate

| December 2026, program of 68 lines, `-O3` | Now | Target |
|---|---|---|
| source to object file | 13 ms | 5 ms |
| of an empty program | 7 ms | 1 ms |
| linking | 21 ms | 1 ms |

## Intermediate representation

[The documentation of fortback](https://github.com/lazy-fortran/fortback/blob/main/docs/ir.md) describes what exists.

- Types: `i8` to `i64`, `u8` to `u64`, `f32`, `f64`, later `f128`. Complex numbers and strings are pairs.
- About 60 operations for a stack of values. Each has a type field, so there is one `add` and not one per type.
- Structured control: `block`, `loop`, `if`, and a jump out of a block, as in WebAssembly. Labels and jumps exist for `goto` and
  `switch` of C. The output for WebAssembly converts them to a loop with a selector around the smallest block that contains the jumps.
- Loops and addresses carry what the source guarantees in each case: independent iterations (`do concurrent`, array
  expressions), arguments that do not overlap because one is changed and none is `target` or `pointer`,
  contiguous memory. LLVM receives this as attributes.
- A readable text form is written and read again, for tests of each half.
- Jumps to a computed address and assembly that jumps, both used by Linux, are designed before the optimisation of loops, because they limit what the
  structured part may assume.
- Places in the source stay with the operations, for messages while the program runs and for debug information.
- It contains nothing that only Fortran can produce. The [C mode](docs/c.md)
  uses it as a second front end. Volatile and atomic access, assembly in the source and jumps to computed
  addresses are added only when a program needs them.

## Two speeds

Time from an edit to the running program comes first. It has to approach what reading the source and writing the
result cost on the machine. ffc optimises on request, without any other program, and leaves the last part to LLVM.

| Way | Work | Compared with |
|---|---|---|
| development, the default | one pass over the tree and one over the IR, machine code written directly into the file or into memory. No text of assembly in between, no assembler, no linker | LIRIC, TinyCC |
| optimised, by ffc | the passes below | gfortran `-O2` |
| optimised, by LLVM | LLVM IR as text | Flang `-O3` |

For the first way:

- Only what changed is translated again: one procedure, kept under its hash. Its code replaces the old one in the finished program, so there is no link step.
- Procedures are translated in parallel, since each needs only the interfaces of others.
- The runtime library is translated once and used as machine code. Programs do not read its source.
- Each stage has a time limit per line in the tests. Exceeding it is a failure like a wrong result.

For the second way, on the IR with the variables of a procedure as values (SSA form), in the order of measured gain:

1. Elementwise expressions in one loop, no temporary array unless source and target overlap, calls with known interface. These need knowledge of Fortran and are always on.
2. Variables in registers, chosen over the whole procedure.
3. Small procedures copied to the place of the call, constant and repeated expressions calculated once.
4. Calculations moved out of loops, addresses of array elements by addition instead of multiplication.
5. Vector instructions for loops whose iterations are independent by the language or by the checks.

The passes are part of [fortback](https://github.com/lazy-fortran/fortback), which also writes ARM64 and code for Intel graphics and plans RISC-V.
Every program works without LLVM. The passes are separate from the first way and cost it nothing.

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
| OpenMP, `do concurrent`, GPU | parallel region in the IR. Threads through calls named as in LLVM's OpenMP library, the same with and without LLVM. [fortrt](https://github.com/lazy-fortran/fortrt) supplies them where LLVM is absent. Devices through fortback |

## Runtime library

In Fortran, in the repository [fortrt](https://github.com/lazy-fortran/fortrt), compiled by ffc. It needs a small set of operations from the system: files, memory,
time, arguments, environment, starting a program, exit. Three small modules supply them: Linux system calls,
the C library (macOS, Windows, programs that also contain C), and FortOS handles. Programs use the
[system interface](https://github.com/lazy-fortran/fortstd/blob/main/SYSTEM.md) of fortstd for everything beyond standard Fortran. On Linux without the C library, the runtime library
supplies the C functions that this interface lists. Number output is
computed with integer arithmetic and correctly rounded. Mathematical functions and numbers with 128 bits are part of the library, also
in Fortran. Where the C library is present, its functions can be used.

Executables for Linux are static and need no linker. If object files or libraries in C are
linked, the system linker is called.

## Small and full compiler

ffc and FortFront are written in [F1](docs/f1.md), a subset of Fortran 2008 without classes, pointers, reals and strings of variable length. ffc never
calculates with real numbers itself: constants are computed with integers.

| List | Content | Size target |
|---|---|---|
| `small.txt` | front end and translation for F1, features of the kernel (`bind(c)`, `volatile`, small integers, C pointers), machine code for x86-64, assembler for the language of the chain, executable file | 30,000 code lines |
| `full.txt` | everything else | 120,000 code lines including the small compiler |

A third list, later in `c.txt`, adds the [C mode](docs/c.md) with at most 20,000 lines of its own. At present they are 5,600.

| Part | Written in | Reason |
|---|---|---|
| every file of ffc and FortFront, in all three lists | F1 | the compiler F1 or the small compiler has to translate it. One style for all files |
| runtime library | F1 where possible, Fortran 2018 where the feature itself is implemented, such as `bind(c)`, real numbers and descriptors | translated by the full compiler, never needed by the chain |
| fo, dat, FortShell and other programs | Fortran 2023 | users of ffc, not part of it |

F1 is ordinary Fortran 2008. Each file compiles without a warning with gfortran as Fortran 2008, 2018 and 2023, and with Flang and LFortran, tested with every
change.

These are lists of files of the same source. Where the small compiler lacks something, a file of the same
name reports it. The small compiler builds the full one.

The full size is a goal without proof: about half of gfortran's front end and library. It is checked after
arrays and input/output are complete, the two largest areas.

## Safety

ffc keeps a check while the program runs for every index, substring, unallocated array, pointer and integer overflow, unless `-O` with an explicit option removes them.
[fortcheck](https://github.com/lazy-fortran/fortcheck) writes a file of proven places, and ffc leaves out the checks there. The file carries the hash of the source and of the
module interfaces used. ffc ignores it if one of them differs, and the trusted chain never uses it. ffc needs neither fortcheck nor a solver.

## Systems with a C library

- Calls follow the convention of the system: System V on Linux, that of ARM on macOS. The convention with all parameters on the stack remains for A2.
- Object files in ELF and Mach-O, linked by the linker of the system, in both directions with gcc and gfortran.
- Constants, types and records differ between systems. ffc reads the headers with its C mode and writes a Fortran module with `bind(C)` interfaces for each system. This replaces small C files
  with constants. fortstd without a C file on Linux and macOS is the goal.
- Debug information in DWARF: lines first, then variables and types.
- Another system is one option, since every output is part of the same program.

## Parity

Compared with the current releases of gfortran, Flang and LFortran:

| Property | Condition |
|---|---|
| language | at least as many correct results as the better of Flang and LFortran in the test collections of gfortran, LFortran and Flang, and all invalid programs rejected that both reject |
| programs | LAPACK, FFTW interface, fpm, stdlib, our own codes give the reference results |
| speed of programs | with LLVM, geometric mean over a public benchmark set at most 1.1 times the time of Flang `-O3` |
| speed of the compiler | development way: an edit in one procedure runs in less time than with every other Fortran compiler, and the whole program is translated faster than by LIRIC from finished IR |
| speed of programs without LLVM | geometric mean at most 1.25 times the time of LLVM with the same source |
| WebAssembly | FortUI and FortShell run in the browser, now built with LFortran |
| parallel | OpenMP and `do concurrent` on threads and on GPUs of Intel and NVIDIA, images |
| use | errors with place and reason, debug information, `--json` |

Unlike the others, ffc translates the whole language without any C or C++ program and can be built from machine code.
Optimised code, OpenMP threads and GPUs need no LLVM: fortback [writes the machine code](https://github.com/lazy-fortran/fortback/blob/main/docs/graphics.md) for GPUs. Several images need a library for PRIF.
