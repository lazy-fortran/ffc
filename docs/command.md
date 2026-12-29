# The command ffc

`ffc` takes the place of `gfortran` in fpm, CMake, Make and scripts. It understands the options of gfortran and produces object files,
archives, shared libraries and programs that link with C and C++.

```sh
make command                                        # writes build/ffc/bin with ffc, gfortran, cc, gcc, c++ and g++
fpm test --compiler $PWD/build/ffc/bin/gfortran
cmake -B build -DCMAKE_Fortran_COMPILER=$PWD/build/ffc/bin/gfortran
```

fpm and CMake recognise a compiler by its name, hence the second name `gfortran`. If a C or C++ compiler links the objects of ffc, it is
used by its name in the same folder, such as `-DCMAKE_CXX_COMPILER=$PWD/build/ffc/bin/g++`. These names pass everything else on to the
real compiler.

| Step | Result |
|---|---|
| `ffc -c a.f90` | checks the file and writes an object file with its source in the section `.fortran` |
| `.mod`, `.smod` | the interface of a module as Fortran text, the source of a module for its submodules. `ffc` comes first in the file, then names of modules and folders |
| link | translates the whole program at once and links with `cc`. From archives it takes the files that the program uses. External procedures that C files call get the names of gfortran, such as `dgesv_` |

Libraries whose `.mod` files come from another compiler need a second set compiled by ffc. `FFC_MODULES` names the folder with their
`.mod` files and one `library.a`, usually `build/ffc/modules`.

## Errors

fortcheck shows all mistakes of a file that ffc rejects, each with its line. Without fortcheck only the first one is shown.

```
x.f90:5:10: error: argument has the wrong type (real(4) instead of integer(4))
  5 |   call q(1.0)
    |          ^
```

`-std=f95`, `f2003`, `f2008`, `f2018` and `f2023` allow only what this edition of the standard has.

## Warnings

With `-Wall`, `-Wextra` or `-Wuninitialized` the link checks the whole program with [fortcheck](https://github.com/lazy-fortran/fortcheck) and prints
its errors as warnings, with `-Werror` as errors. So it also finds what no single file shows, such as a value that another procedure has to
give first:

```
main.f90:6:20: warning: the call reads a%s%flux, which has no value here: a
```

`make command` builds fortcheck if `fpm` 0.14 is there. Otherwise ffc takes it from `PATH`, and without it there are no warnings.

## Differences from gfortran

- With `-fopenmp` a program has threads, but a task runs at once in the thread that meets it and `target` runs on the host. Without it a
  program runs in one thread. Directives of OpenACC are comments.
- The code is not optimised. In the plasma codes tried it takes 10 to 20 times as long as that of `gfortran -O3`.
- Errors in the types of a file are found when it is compiled, those between files when they are linked.
- `sin`, `exp`, `x**n` and other elementary functions have the bits of gfortran, because they come from the C library, or multiply in
  the same order. Without the command, ffc rounds these functions correctly instead.
- `-fdefault-integer-8`, `-fdefault-real-8`, `-freal-4-real-8` and the like hold for the whole program that is linked.
- `-fno-automatic` keeps the variables of procedures that are not recursive, `-finit-local-zero`, `-finit-integer=n`,
  `-finit-real=zero|inf|-inf|nan|snan`, `-finit-logical=true|false`, `-finit-character=n` and `-finit-derived` give variables a value that
  the program gives none, and `-fno-sign-zero` makes `sign(1.0, -0.0)` positive.
- `-fno-align-commons` leaves no gaps in common blocks. Without it a variable begins at a multiple of its size, as with gfortran.
- `-fcheck=all` and its parts `bounds`, `do`, `pointer` and `recursion` stop the program at a mistake with the messages of gfortran:
  indices, sections, parts of texts, shapes and lengths that do not fit, loops with step 0 or a changed variable, arguments without
  memory and recursion that is not declared. `mem`, `bits` and `array-temps` have no effect.
- Runs on Linux x86-64 only.

`make test-command` builds a program from Fortran and C in three ways, and compares its output with that of gfortran.
