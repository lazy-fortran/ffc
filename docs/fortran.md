# Fortran mode

`fortran_to_a2` translates a whole Fortran program to the [intermediate representation](ir.md) and from there to the language of A2. It knows
[Core](https://github.com/lazy-fortran/standard/blob/main/docs/core.md), in which ffc itself is written, and rejects everything else with its line.

```text
cat program.f90 fortrt_strings.f90 fortrt_stop.f90 | fortran_to_a2 > program.a2
cat program_start.a2 library/memory.a2 program.a2 | a2 > program
```

[FortFront](https://github.com/lazy-fortran/fortfront) reads the source and finds all names, types and errors.
[fortrt](https://github.com/lazy-fortran/fortrt) is the runtime library, translated with each program.

| File | Content |
|---|---|
| [fortran_layout](../src/fortran/fortran_layout.f90) | sizes, places of components, names in the output, initial values |
| [assembly_calls](../src/fortran/assembly_calls.f90) | procedures that are not in the program: assembly of FortOS |
| [fortran_values](../src/fortran/fortran_values.f90) | expressions, addresses, calls |
| [fortran_output](../src/fortran/fortran_output.f90) | procedures, statements, memory of allocatable arrays |

## Representation

| Object | In memory and as argument |
|---|---|
| `integer`, `logical` | 1 to 8 bytes. As argument with `intent(in)` its value, otherwise its address. An external procedure always gets the address |
| `character` | its bytes. As argument its address and its length |
| derived type | components in their order, each at a multiple of its size. As argument its address |
| array of constant size | its elements |
| `allocatable` array, dummy array | a descriptor of 40 bytes: address of the first element or 0, address of the element with index 0, first index, number of elements, distance between two elements |

A procedure that is called and not in the program is assembly of FortOS with the label `x_NAME`. For each one the output has a procedure that passes the arguments in the
form of F1. Such programs also need [for_assembly.a2](../src/fortran/library/for_assembly.a2). `make test-kernel` translates the kernel of FortOS like this. The kernel then
builds the whole chain and itself from the seed with the same bytes as on Linux.

`make test-fortran` compares the output of programs with gfortran. It also translates ffc with itself: the result writes the same bytes as the compilers built by F1 and
by gfortran.
