# The command ffc

`ffc` takes the place of `gfortran` in fpm, CMake, Make and scripts. It understands the options of gfortran and produces object files,
archives, shared libraries and programs that link with C and C++.

```sh
fo build --release && fo run --release make_command     # writes build/ffc/bin with ffc, gfortran, cc, gcc, c++ and g++
fpm test --compiler $PWD/build/ffc/bin/gfortran
cmake -B build -DCMAKE_Fortran_COMPILER=$PWD/build/ffc/bin/gfortran
```

fpm and CMake recognise a compiler by its name, hence the second name `gfortran`. If a C or C++ compiler links the objects of ffc, it is
used by its name in the same folder, such as `-DCMAKE_CXX_COMPILER=$PWD/build/ffc/bin/g++`. These names pass everything else on to the
real compiler.

| Step | Result |
|---|---|
| `ffc -c a.f90` | writes an object file with machine code, and with the source in the section `.fortran` |
| `.mod`, `.smod` | the interface of a module as Fortran text, the source of a module for its submodules. `ffc` comes first in the file, then names of modules and folders. Procedures of up to 300 tokens stand there with their bodies, which the optimiser reads in place of calls |
| link | calls `cc` with the runtime library `libffc.a` |

| Symbol in an object file | Meaning |
|---|---|
| `m.p`, `m.x` | procedure or variable of the module `m`, called by the convention of ffc |
| `p_` | external procedure `p` for C and other compilers, with the names and calls of gfortran, or the common block `p` |
| `p_.ffc.R.A` | the same procedure for object files of ffc. `R` and `A` stand for the way the result and the arguments are passed. If caller and procedure do not agree, the linker reports the missing name |
| `.table.m.t` and other weak names | table of the type `t` and procedures that copy or free its values. Each file that needs one has it, and the linker keeps one |

Each file is translated with the interfaces of those modules of the runtime library whose names it has. If another one turns out to be
needed, it is translated again with all of them.

Libraries whose `.mod` files come from another compiler need a second set compiled by ffc. `FFC_MODULES` names the folder with their
`.mod` files and one `library.a`, usually `build/ffc/modules`.

## Processors

| Option | Code |
|---|---|
| none, `-march=x86-64`, `-march=x86-64-v2` | runs on every x86-64 processor, and loops use AVX2 if the processor has it |
| `-march=x86-64-v3`, `-mavx2 -mfma` | needs AVX2 and FMA (Intel from Haswell, AMD from Zen on) |
| `-march=native` | what the processor of this computer has |
| `-march=haswell`, `znver3` and other names of gfortran | v3 or the base, whichever the processor has |

On macOS ARM64, `-march=` and `-mcpu=` accept the names of gfortran and all give the same code, which runs on every Mac from M1 on. Each of them has FMA and NEON.

`x86-64-v4` gives the code for v3. With FMA, `x*y + z` is rounded once, as with gfortran. `-ffp-contract=off` rounds twice. C files that
`ffc` translates itself get the code of the base.

With FMA, these functions for `real64` come from fortrt and stand in place of their calls: `exp`, `log`, `log10`, `sin`, `cos`, `tan`,
`asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `hypot` and `**`. Their error is below one unit in the
last place, and a loop gives the same bits as a single call.

Without FMA or for `real32`, loops with `-O3` call `exp`, `log`, `sin`, `cos` and `**` for 4 or 8 numbers at once, as gfortran does from `-O2` on.
These functions are part of glibc (libmvec) and allow 4 units in the last place. On macOS they take 2 or 4 numbers and are part of the C
library. Without `-O3`, these numbers come from the more exact functions for one number.

The standard leaves the order open in which `sum`, `dot_product`, `matmul` and `norm2` add. `ffc` adds from the first element to
the last. With `-O3` it adds several elements at once, and the last digits can differ. `-fassociative-math` and `-fno-associative-math`
choose this without regard to the level. A loop always keeps its order.

## Errors

ffc shows up to 25 mistakes of a file, each with its line. Mistakes of the syntax come first.

```
x.f90:5:10: error: argument has the wrong type (real(4) instead of integer(4))
  5 |   call q(1.0)
    |          ^
```

`-std=f95`, `f2003`, `f2008`, `f2018` and `f2023` allow only what this edition of the standard has.
`-fpermissive` accepts programs that gfortran rejects, but ifx, Flang, nvfortran or LFortran take.

## Warnings

`ffc a.f90` and other builds straight from source files check these files with [fortcheck](https://github.com/lazy-fortran/fortcheck) by the rules of
[Safe Fortran](https://github.com/lazy-fortran/standard/blob/main/docs/safe-fortran.md). Warnings are printed for what is wrong each time, for memory leaks, data races and
pointers to memory that is gone. One line says how many places are not proven to be right, and `-Wstrict` lists them. `!$fo unsafe(pointer): reason` in a file allows
pointers there. The program is built in spite of warnings, unless `-Werror` is there, and `-w` turns the check off. The steps `-c` and link of tools such as CMake and fpm
are not slowed down by it: `fo build` checks the changed files of a project itself.

With `-Wall`, `-Wextra` or `-Wuninitialized` the link checks the whole program with [fortcheck](https://github.com/lazy-fortran/fortcheck) and prints
its errors as warnings, with `-Werror` as errors. So it also finds what no single file shows, such as a value that another procedure has to
give first:

```
main.f90:6:20: warning: the call reads a%s%flux, which has no value here: a
```

`make_command` also builds fortcheck. If `build/ffc` has none, ffc takes it from `PATH`, and without it there are no warnings.

With fpm in place of fo: `fpm build --profile release && fpm run --profile release make_command`.

## Differences from gfortran

- With `-fopenmp` a program has threads, but a task runs at once in the thread that meets it and `target` runs on the host. Without it a
  program runs in one thread. With `-fopenacc` the directives of OpenACC are checked and the program runs on the host without them.
- The code is always optimised. `-O0` to `-O3` differ only in functions for several numbers at once and in the order of sums, see [processors](#processors).
- Errors in the types of a file are found when it is compiled. Between files `-Wall` finds them at the link.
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
- `-cpp` and names like `.F90` go through a preprocessor of its own, [preprocessor](../src/driver/preprocessor.f90), which follows the rules of gfortran.
- Runs on Linux x86-64 and macOS ARM64.
- `real(10)` has its 80 bits on every processor, also where gfortran has no such kind. On ARM64 no C type is the same, and `selected_real_kind` and `real_kinds` do not offer it, as with gfortran there.

`fo test command` builds a program from Fortran and C in three ways, and compares its output with that of gfortran.
