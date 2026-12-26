# C mode

`c_to_a2` translates a whole C program to the [intermediate representation](IR.md) and from there to the language of A2. It reads one archive in the tar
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

## Language

C90 and the parts of C99 that common programs use: `long long`, `_Bool`, `//`, declarations between statements, `inline`, `restrict`, designated initial values,
flexible arrays, macros with a variable number of arguments. The types have the sizes of Linux on x86-64, `char` has a sign. Predefined are `__STDC__`,
`__x86_64__` and `__ffc__`.

Missing are arrays of variable length, compound literals, complex numbers, numbers of 80 bits (`long double` is `double`) and the extensions of GCC, such as
statements in expressions and assembly.

An invalid program is rejected with file and line. The mode has no warnings: it is made for programs that another compiler has already checked.

## Library

[library](c/library) contains the functions of the standard that GCC and binutils use, on top of the five operations of a program. A program reads the files of an archive
and writes an archive of the files it changed. The first file holds the arguments, `-` is the standard output. Any other input is the standard
input.

The library is in C, because ffc translates C before it translates Fortran. Its files are replaced one by one by the C interface of
[fortrt](https://github.com/lazy-fortran/fortrt), which is Fortran exported by `bind(C)`.

## Structure

| File | Content |
|---|---|
| [c_words](c/c_words.f90), [c_files](c/c_files.f90), [c_tokens](c/c_tokens.f90) | names, the archive, tokens |
| [c_preprocessor](c/c_preprocessor.f90), [c_numbers](c/c_numbers.f90) | macros and conditions, constants |
| [c_types](c/c_types.f90), [c_symbols](c/c_symbols.f90), [c_data](c/c_data.f90) | types, names in scope, initial values |
| [c_tree](c/c_tree.f90), [c_parser](c/c_parser.f90), [c_output](c/c_output.f90) | expressions, grammar, output |

`make test-c` compares programs with gcc and the compiler built by F1 with the one built by gfortran, and checks that invalid programs are rejected.
