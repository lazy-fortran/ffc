# Fortran mode

`fortran_to_a2` translates a whole Fortran program to the [intermediate representation](ir.md) and from there to the language of A2. What it does not
know yet it rejects with the line.

```sh
cat program.f90 library.x86_64 | fortran_to_a2 > program.a2
cat src/program_start.a2 src/fortran/library/{memory,system_call_x86_64}.a2 program.a2 | a2 > program
```

[FortFront](https://github.com/lazy-fortran/fortfront) reads the source and finds all names, types and errors.
[fortrt](https://github.com/lazy-fortran/fortrt) is the runtime library. [store_library](../src/fortran/store_library.f90) translates it once, when ffc is built, into one file:
the interfaces of its modules in Fortran, a byte 0, and each procedure as text for A2 with the names that it uses. The program gets the procedures that it needs.
Translating a small program takes 0.02 s with this file and 0.07 s with the source of the library, which works as well. The file is no part of
the repository. ffc built from the seed and ffc built by gfortran write the same bytes.

| File | Content |
|---|---|
| [fortran_layout](../src/fortran/fortran_layout.f90) | sizes, places of components, names in the output, initial values |
| [assembly_calls](../src/fortran/assembly_calls.f90) | procedures that are not in the program: assembly of FortOS |
| [fortran_values](../src/fortran/fortran_values.f90) | expressions, addresses, calls |
| [fortran_types](../src/fortran/fortran_types.f90) | tables of types, copies and release of their components |
| [fortran_transfer](../src/fortran/fortran_transfer.f90) | input and output: calls of the runtime library |
| [fortran_output](../src/fortran/fortran_output.f90) | procedures, statements, memory of allocatable variables |
| [used_procedures](../src/used_procedures.f90) | leaves out procedures and data that nothing uses |
| [stored_library](../src/stored_library.f90) | reads and writes the library that was translated in advance |

## State

| Area | Works | Rejected |
|---|---|---|
| Types | integers and logicals to 8 bytes, reals and complex numbers of 4 and 8 bytes, texts, derived types with components of any kind | reals of 10 and 16 bytes, integers of 16 bytes |
| Arrays | sections, expressions, masks, `sum`, `maxloc`, `matmul`, `dot_product` and so on, `where`, `forall`, `allocatable`, pointers, assumed rank | `reshape`, `transpose`, `spread`, `pack`, `unpack`, `cshift`, `eoshift` |
| Procedures | generic names, operators, `optional`, procedure pointers, internal procedures as arguments, classes, `select type` | `final`, statement functions, `entry`, several return labels |
| Input and output | formats, lists, files, internal units, `inquire`, `iostat` | `namelist`, asynchronous transfer |
| Functions | those for bits and texts, `sqrt`, `exp`, `log`, `sin`, `cos`, powers, `nint`, `floor`, `mod`, `sign`, `abs`, `min`, `max`, `merge`, `transfer` of single values | `tan`, `atan2`, `gamma` and other mathematical ones, those of complex numbers, time, random numbers, command line |
| Older features | labels, computed `goto`, arithmetic `if`, `data` | `common`, `equivalence`, `block data` |
| Parallel | `do concurrent` in one thread | images, coarrays, OpenMP |

`exp`, `log`, `sin`, `cos` and powers of reals are correctly rounded, so their results have the same bits on every processor. Exception: `x**3` with a
constant 3 is `x*x*x`. As ffc translates the library without optimisation, they take 140 to 440 ns, about 12 times as long as the library translated by gfortran.

An index outside of its array is not noticed yet.

## Rules for the source of `fortran_to_a2`

[F1](../chain/f1.f90) translates `fortran_to_a2`, that is its own files and those of FortFront. F1 reads them once from top to bottom and knows less than all of Core. It rejects the following with the line. All other
programs are translated by `fortran_to_a2` and may use what it knows.

| Not used | Instead |
|---|---|
| a function of type `integer(int64)` before its definition | the function stands before its first use |
| default values of components | assignments, or simple variables with an initial value |
| `x(i:)`, `x(:j)` | both bounds |
| names of loops, renaming in `use`, `interface` | |
| `case default` in front of another `case` | `case default` at the end |
| `character(len=*), parameter`, `parameter :: a(3) = 0` | the length, one value for each element, for one dimension: `parameter :: a(3) = [1, 2, 3]` |
| copies and local variables of a type with allocatable components | `intent(inout)` arguments, variables of a module |

## Representation

| Object | In memory and as argument |
|---|---|
| `integer`, `logical`, `real` | 1 to 8 bytes. As argument with `intent(in)` its value, otherwise its address. An external procedure always gets the address |
| `character` | its bytes. As argument its address and its length |
| derived type | components in their order, each at a multiple of its size. As argument its address |
| array of constant size | its elements. As argument the address of the first one |
| `allocatable`, `pointer`, class, array `(:)` | the descriptor of `ISO_Fortran_binding.h`: address, bytes of an element, version, rank, then for each dimension first index, number of elements and distance in bytes. For a class the address of the table of the type follows |
| table of a type | bytes, table of the parent, procedures for copy and release, initial value, procedures bound to the type |
| procedure as argument or pointer | its address and the address of the variables of the procedure around it |

A procedure that is called and not in the program is assembly of FortOS with the label `x_NAME`. For each one the output has a procedure that passes the arguments in the
form of F1. Such programs also need [for_assembly.a2](../src/fortran/library/for_assembly.a2). `make test-kernel` translates the kernel of FortOS like this. The kernel then
builds the whole chain and itself from the seed with the same bytes as on Linux.

`make test-programs` compares the collection of FortFront with gfortran and fails for a wrong result. `make test-fortran` compares the output of programs with gfortran. It also translates ffc with itself: the result writes the same bytes as the compilers built by F1 and
by gfortran.
