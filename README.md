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

With gfortran and [fo](https://github.com/lazy-fortran/fo), on Linux x86-64:

```sh
fo build --release && fo run --release make_command     # the command ffc in build/ffc/bin, in the place of gfortran
fo test                                                 # compares with gfortran and gcc, needs Node too
```

fpm 0.14 does the same with `fpm build --profile release && fpm run --profile release make_command` and `fpm test`. On macOS ARM64
`fo test` works too, but without the C mode and the command ffc, which need Linux on x86-64.

From the seed, without another compiler, on Linux x86-64 or ARM64. On macOS ARM64 gfortran makes the first program, which starts the others:

```sh
sh bootstrap.sh hello.f90     # builds the chain up to ffc, which translates itself to the same bytes, then translates and runs the program
```

`fpm.toml` names the commits of FortFront, fortrt, fortback and fortseed. `sh archive.sh` puts them and ffc into one file, which needs no network.

The compiler used until December 2026, with LIRIC as code generator, is in [ffc-archive](https://github.com/lazy-fortran/ffc-archive).

## License

MIT
