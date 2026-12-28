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
| link | translates the whole program at once and links with `cc`. From archives it takes the files that the program uses |

Libraries whose `.mod` files come from another compiler need a second set compiled by ffc. `FFC_MODULES` names the folder with their
`.mod` files and one `library.a`, usually `build/ffc/modules`.

## Differences from gfortran

- A program runs in one thread. Lines with `!$` are active, but directives of OpenMP and OpenACC are comments.
- The code is not optimised. In the plasma codes tried it takes 10 to 20 times as long as that of `gfortran -O3`.
- Errors in the types of a file are found when it is compiled, those between files when they are linked.
- `sin`, `exp`, `x**n` and other elementary functions have the bits of gfortran, because they come from the C library, or multiply in
  the same order. Without the command, ffc rounds these functions correctly instead.
- Options that change the kinds of numbers, such as `-fdefault-real-8`, are rejected.
- Runs on Linux x86-64 only.

`make test-command` builds a program from Fortran and C in three ways, and compares its output with that of gfortran.
