# ffc

ffc, the Fortran Fortran Compiler, translates Fortran without a program in C or C++. It is written in
[F1](docs/f1.md), a small subset of Fortran 2008, and can be built from machine code by the
[compiler chain of FortOS](https://github.com/lazy-fortran/fortseed) as well as by gfortran, Flang and LFortran.

| Mode | State |
|---|---|
| [C](docs/c.md) | translates GCC 4.0.4 and binutils 2.17 |
| [Fortran](docs/fortran.md) | translates Fortran 2023, ffc itself, the kernel of FortOS, and with the [command ffc](docs/command.md) whole projects built by fpm, CMake or Make |

```text
source -> FortFront (Fortran) or src/c (C) -> intermediate representation -> machine code
```

The front end for Fortran is [FortFront](https://github.com/lazy-fortran/fortfront), the runtime library is
[fortrt](https://github.com/lazy-fortran/fortrt), the back end is [fortback](https://github.com/lazy-fortran/fortback).
[DESIGN.md](DESIGN.md) describes the target, [PLAN.md](PLAN.md) the steps and
[the documentation of fortback](https://github.com/lazy-fortran/fortback/blob/main/docs/ir.md) the intermediate representation.

## Build and test

FortFront, fortrt and fortback stand beside ffc. gfortran builds the compiler with [fo](https://github.com/lazy-fortran/fo) or fpm,
on Linux and on macOS ARM64, where it translates but does not make programs yet:

```sh
fo build
```

`make` builds it from the seed, without another compiler, and the command `ffc` with its library, on Linux x86-64. `FORTFRONT`, `FORTRT` and
`FORTBACK` may give other places. fortseed and fortback are downloaded at fixed commits if they are not there.

```sh
make -j all command                                 # the command ffc in build/ffc/bin, in the place of gfortran
fo test                                             # compares it with gfortran and gcc
make -j -O test                                     # the same and the chain from the seed
```

The tests need gfortran, gcc and Node.

The compiler used until December 2026, with LIRIC as code generator, is in [ffc-archive](https://github.com/lazy-fortran/ffc-archive).

## License

MIT
