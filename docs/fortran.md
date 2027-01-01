# Fortran mode

`fortran_to_a2` translates a whole Fortran program to the [intermediate representation](https://github.com/lazy-fortran/fortback/blob/main/docs/ir.md) and from there to the language of A2. What it does not
know yet it rejects with the line.

```sh
cat program.f90 library.x86_64 | fortran_to_a2 > program.a2
cat src/program_start.a2 src/fortran/library/{memory,system_call_x86_64,float_state_x86_64}.a2 program.a2 | a2 > program
```

[FortFront](https://github.com/lazy-fortran/fortfront) reads the source and finds all names, types and errors.
[fortrt](https://github.com/lazy-fortran/fortrt) is the runtime library. [store_library](../app/store_library.f90) translates it once, when ffc is built, into one file:
the interfaces of its modules in Fortran, a byte 0, and each procedure as text for A2 with the names that it uses. The program gets the procedures that it needs.
Translating a small program takes 0.02 s with this file and 0.07 s with the source of the library, which works as well. The file is no part of
the repository. ffc built from the seed and ffc built by gfortran write the same bytes.

| File | Content |
|---|---|
| [fortran_layout](../src/fortran/fortran_layout.f90) | sizes, places of components, names in the output, initial values |
| [assembly_calls](../src/fortran/assembly_calls.f90) | procedures that are not in the program: assembly |
| [fortran_values](../src/fortran/fortran_values.f90) | expressions, addresses, calls |
| [fortran_types](../src/fortran/fortran_types.f90) | tables of types, copies and release of their components |
| [fortran_transfer](../src/fortran/fortran_transfer.f90) | input and output: calls of the runtime library |
| [fortran_output](../src/fortran/fortran_output.f90) | procedures, statements, memory of allocatable variables |
| [used_procedures](../src/used_procedures.f90) | leaves out procedures and data that nothing uses |
| [stored_library](../src/stored_library.f90) | reads and writes the library that was translated in advance |

## State

ffc translates Fortran 2023 except for the parts below. The results for the test suites of Fujitsu, gfortran and LFortran stand in
[fortsuite](https://github.com/lazy-fortran/fortsuite).

| Area | Limit |
|---|---|
| OpenMP | with `-fopenmp` or `directives(openmp)` in the first line. A task runs at once in the thread that meets it, teams run one after the other and `target` on the host |
| Parallel | one image. Directives of OpenACC are checked with `-fopenacc` and change nothing in the program |
| Checks | an index outside of its array is only noticed with `-fcheck=bounds` |
| Input and output | asynchronous transfer happens at once |

Without the C library, `exp`, `log`, `sin`, `cos` and powers of reals are correctly rounded, so their results have the same bits on every processor. Exception: `x**3` with a
constant 3 is `x*x*x`.

## Programs with C

With `processor(aarch64)` in the first line, for the program and for `store_library`, the output is for ARM64, still without the C convention.
`PROCESSOR=aarch64 sh bootstrap.sh` builds the whole chain for it, on another processor in `qemu-aarch64`. On macOS
[starter](../macos/starter.f90) runs the programs and
[fortrt_linux_calls](https://github.com/lazy-fortran/fortrt/blob/main/macos/fortrt_linux_calls.f90) calls the system. ARM64 does not stop at a division of
integers by zero, and most of its processors do not know `ieee_set_halting_mode`.

With `links(c)` in the first line, such as `!$fo language(gnu) links(c)`, the output has the names and calls of the C convention on
x86-64 or, with `processor(aarch64)`, ARM64, for macOS with `system(macos)` in front, and [object_file](https://github.com/lazy-fortran/fortback/blob/main/app/object_file.f90) makes an object file of it. Elementary functions then come from the C library.
With `exports(NAME,NAME)` in the first line of all, C can call these external procedures without `bind(c)` as `NAME_`, as with gfortran,
and with `exports(*)` all of them.

Variables and common blocks with `bind(c)` are symbols of the object file, and so are the common blocks in `exports`, as `NAME_`. If a C
file defines such a variable, `data(NAME,NAME)` in the first line says so and the program uses the variable of C.

With `output(object)` in the first line the output is one object file of a program whose other files are translated on their own, for
[object_writer](../src/driver/object_writer.f90). `modules(elsewhere)` in the first line of a file means that its modules stand in another
object file. The [command ffc](command.md) works like this for the usual build tools.

## Language of the source

`fortran_to_a2` itself, that is its own files and those of FortFront, uses only the Fortran of [F1](f1.md), which translates it. Every other program may use what `fortran_to_a2` knows.

## Representation

| Object | In memory and as argument |
|---|---|
| `integer`, `logical`, `real` | 1 to 8 bytes. As argument with `intent(in)` its value, otherwise its address. An external procedure always gets the address |
| `character` | its bytes. As argument its address and its length |
| derived type | components in their order, each at a multiple of its size. As argument its address |
| array of constant size | its elements. As argument the address of the first one. As result of a function too, in memory of the caller |
| `allocatable`, `pointer`, class, array `(:)` | the descriptor of `ISO_Fortran_binding.h`: address, bytes of an element, version, rank, attribute, type, then for each dimension first index, number of elements and distance in bytes. For a class the address of the table of the type follows |
| scalar `allocatable` or `pointer` of a fixed type, as component or argument | only the address, 0 without a target. A procedure with `bind(C)` gets the descriptor |
| table of a type | bytes, table of the parent, procedures for copy and release, initial value, procedures bound to the type |
| procedure as argument or pointer | its address and the address of the variables of the procedure around it |

A procedure that is called and not in the program is assembly with the label `x_NAME`. For each one the output has a procedure that passes the arguments in the
[form of F1](f1.md#procedures-in-assembly). The kernel of FortOS is translated like this. It then
builds the whole chain and itself from the seed with the same bytes as on Linux.

[fortsuite](https://github.com/lazy-fortran/fortsuite) runs the test suites of Fujitsu, gfortran and LFortran and well-known projects with ffc. `fo test programs` compares the collection of FortFront with gfortran and fails for a wrong result. `fo test fortran` compares the output of programs with gfortran. It also translates ffc with itself: the result writes the same bytes as the compilers built by F1 and
by gfortran.
