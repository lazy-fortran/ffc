# C mode

`c_to_a2` translates a whole C program to the [intermediate representation](https://github.com/lazy-fortran/fortback/blob/main/docs/ir.md) and from there to the language of A2. It reads one archive in the tar
format and needs neither a file system nor a linker. It translates GCC 4.0.4 and binutils 2.17, which then translate themselves.

```text
run c_to_a2 < archive > program.a2
show program_start.a2 program.a2 > text
run a2 < text > program
```

The first file of the archive holds the commands, separated by blanks or lines:

| Command | Meaning |
|---|---|
| `NAME.c` | translates this file. All files form one program |
| `-I FOLDER`, `-D NAME[=VALUE]` | as usual, for the files behind it |
| `-N` | forgets the folders and definitions |
| `-E`, `-R` | writes the tokens after the preprocessor, or the intermediate representation |
| `-W` | writes a [WebAssembly module](https://github.com/lazy-fortran/fortback/blob/main/docs/ir.md) instead. Lua 5.4 and SQLite 3.51 run in this form. For SQLite the compiler takes 1 s and 280 MB |

## Language

C90 and the parts of C99 that common programs use: `long long`, `_Bool`, `//`, declarations between statements, `inline`, `restrict`, designated initial values,
flexible arrays, macros with a variable number of arguments. The types have the sizes of Linux on x86-64, `char` has a sign. Predefined are `__STDC__`,
`__x86_64__` and `__ffc__`.

Missing are arrays of variable length, compound literals, complex numbers, numbers of 80 bits (`long double` is `double`) and the extensions of GCC, such as
statements in expressions and assembly.

`setjmp` may stand anywhere except in `?:`, `&&` and `||` of a WebAssembly module.

An invalid program is rejected with file and line. The mode has no warnings: it is made for programs that another compiler has already checked.

## Library

The [library](https://github.com/lazy-fortran/fortrt/tree/main/c) in fortrt contains the functions of the standard that GCC and binutils use, on top of the five operations of a program. A program reads the files of an archive
and writes an archive of the files it changed. The first file holds the arguments, `-` is the standard output. Any other input is the standard
input.

A program gets one of two lower parts of this library, by the files that stand in the commands:

| Files | A program runs |
|---|---|
| `start.c files.c` | anywhere, with an archive as input and output as above |
| `linux/*.c` | in the Linux layer of FortOS, also in a browser, with its files, processes, pipes, signals and terminal. Only as a module |

The second one contains the functions of POSIX that Lua, SQLite and similar programs use. It calls the system by `_ffc_linux(number, 6 arguments)`
with the numbers and structures of Linux on x86-64. There is no `fork`: a module cannot copy itself, so programs start others with
`posix_spawn`, `system` or `popen`. Lua 5.4 and the shell of SQLite 3.51 run unchanged, with real files.

The library is in C, because ffc translates C before it translates Fortran. Its files are replaced one by one by
Fortran exported by `bind(C)`.

## Structure

| File | Content |
|---|---|
| [c_words](../src/c/c_words.f90), [c_files](../src/c/c_files.f90), [c_tokens](../src/c/c_tokens.f90) | names, the archive, tokens |
| [c_preprocessor](../src/c/c_preprocessor.f90), [c_numbers](../src/c/c_numbers.f90) | macros and conditions, constants |
| [c_types](../src/c/c_types.f90), [c_symbols](../src/c/c_symbols.f90), [c_initial_values](../src/c/c_initial_values.f90) | types, names in scope, initial values |
| [c_tree](../src/c/c_tree.f90), [c_parser](../src/c/c_parser.f90), [c_output](../src/c/c_output.f90) | expressions, grammar, output |

`make test-c` compares programs, as machine code and as modules, with gcc and the compiler built from the seed with the one built by gfortran, and checks that invalid programs are rejected.
