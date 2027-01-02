# The command ffc

`ffc` takes the place of `gfortran` in fpm, CMake, Make and scripts. It understands the options of gfortran and produces object files,
archives, shared libraries and programs that link with C and C++.

```sh
fo build --release     # writes build/ffc/bin with ffc, gfortran, cc, gcc, c++ and g++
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

`x86-64-v4` gives the code for v3. C files that
`ffc` translates itself get the code of the base.

The mathematical functions come from fortrt. `ffc` links `libm` only if the program itself calls a function of C that is in it. The
error of each real function is below one unit in the last place. Each processor gives the same bits, and so do a loop that takes several
numbers at once and a single call. If the processor has AVX2 and FMA, loops take several numbers at once for `exp`, `log`, `sin`,
`cos` and `**` also without `-march=`, and with it for all elementary functions. For
`real32`, the results up to `-O2` are in practice the numbers next to the exact values. With `-O3`, most functions take up to twice as
many numbers at once, with errors up to 0.98 units.

### Rounding

| Level | Sums | `x*y + z` with FMA | Functions |
| --- | --- | --- | --- |
| `-ffp-model=strict` | in the order of the program | two roundings, the same bits on each processor | the number next to the exact value, slower |
| default | `sum`, `dot_product`, `matmul` and `norm2` add several elements at once, loops in the order of the program | one rounding, but two for `(x*y) + z` and `s = s + x*y` | error below one unit in the last place |
| `-ffast-math`, `-Ofast` | in any order, several elements at once | one rounding | as with `-O3` |

In a complex product, one of the two products in each part is rounded on its own. In `s = s + x*y`, the next sum waits for the last one, and processors add faster than they multiply and add, by a third on AMD Zen 3.

The level `-O` does not change the results, except for the `real32` functions above and for the sign of a zero that `max`, `min`, `maxval` or
`minval` finds among zeros of both signs. The standard leaves the order of the additions in `sum`, `dot_product`, `matmul` and `norm2`
to the compiler. A program gives the same bits in each run and on each processor, but `-march=` can change the last digit of such a sum.
`-fno-associative-math` adds from the first element to the last. `-Ofast` is `-O3 -ffast-math`. Single options count more
than the level if they stand behind it:

| Option | Effect |
| --- | --- |
| `-fassociative-math` | the terms of sums over a loop are added in any order, too |
| `-freciprocal-math` | `x/y` becomes `x*(1/y)` where `1/y` is known or stays the same in a loop, and complex quotients have the short formula |
| `-fno-signed-zeros` | the largest or smallest value of a loop with `if (x > m) m = x` is found with several elements at once |
| `-fno-protect-parens` | `(x*y) + z` gets one rounding |
| `-ffp-contract=off` | `x*y + z` gets two roundings |

Short procedures of modules in other files are put in place of their calls at each level, as `.mod` files hold their statements. So a build
translates the files that use a module again if such a procedure changes. `-fno-lto` keeps the calls and the statements out of the `.mod` file,
which then only changes with the interface. A `.mod` file that stays the same is not written again.
`-O0` includes `-fno-lto` and runs `do concurrent` in one thread, as such a build is for the search for mistakes.

`-fconventional` is for fair comparisons with other compilers. At each level it leaves out what gfortran and Flang do only with further
options: calls of procedures in other files stay, `sum`, `dot_product`, `matmul` and `norm2` add in order, and `do concurrent` runs in one thread.

`-fp-model=` of ifx and `-Kieee`, `-Mfma`, `-Mnofma` and `-Mfprelaxed` of nvfortran choose the same. `-ffinite-math-only` and
`-fno-trapping-math` are accepted and change nothing.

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

- With `-fopenmp` a program has as many threads as processors, or `OMP_NUM_THREADS`. A waiting thread looks for about 0.1 ms and then sleeps, with
  `OMP_WAIT_POLICY=passive` or more threads than processors it sleeps at once.
- `do concurrent` runs on several threads, also without `-fopenmp`, if its work takes longer than they need to start. One thread begins and
  measures this. `OMP_NUM_THREADS` holds here too, and `-fdo-concurrent-to-openmp=none` keeps one thread. `reduce` adds pieces of the loop in
  a fixed order, so the result does not depend on the number of threads. A loop stays in one thread if it changes an array without the index
  of the loop as a subscript, a pointer, or a scalar that it reads before, such as `s = s + x` without `reduce`.
- A task runs at once in the thread that meets it and `target` runs on the host. Without `-fopenmp` a
  program runs in one thread. With `-fopenacc` the directives of OpenACC are checked and the program runs on the host without them.
- The code is always optimised. `-O1` to `-O3` differ only in functions for several numbers at once, see [processors](#processors).
- Errors in the types of a file are found when it is compiled. Between files `-Wall` finds them at the link.
- `sin`, `exp`, `x**y` and other elementary functions have an error below one unit in the last place, so this digit can differ from that of
  gfortran. Without the command, ffc rounds them correctly.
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

## FortOS

`--system=fortos` makes a program for FortOS, on Linux or there. Object files and archives are those of Linux with other system calls, so build tools work in the same
way. The [linker](../src/driver/image_linker.f90) is a part of ffc. FortOS puts the code of every program at 8000c00000 and its memory at 8040000000, so all addresses are final.
The program is the code, the lists of procedures for start and end, and the data, which the [start code](../src/object_start_fortos.a2) copies into the memory. `__fortos__` is
defined for the preprocessor. A process has one thread, so a `threadprivate` variable is plain data.

ffc itself becomes such a program with

```sh
fpm install --compiler build/ffc/bin/gfortran --profile release --flag --system=fortos --prefix FOLDER
```

It expects `describe_file`, `fortran_to_a2`, `library_fortos.parts`, `libffc_fortos.a` and `target` in `/opt/fortos/lib/ffc`.
