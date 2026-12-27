# ffc

ffc, the Fortran Fortran Compiler, translates Fortran without a program in C or C++. It is written in
[Core](https://github.com/lazy-fortran/standard/blob/main/docs/core.md), a small subset of Fortran 2008, and can be built from machine code by the
[compiler chain of FortOS](https://github.com/lazy-fortran/fortos/blob/main/design/CHAIN.md) as well as by gfortran, Flang and LFortran.

| Mode | State |
|---|---|
| [C](docs/c.md) | translates GCC 4.0.4 and binutils 2.17 |
| [Fortran](docs/fortran.md) | translates ffc itself, the kernel of FortOS and 89 % of the 1,789 programs in the [collection of FortFront](https://github.com/lazy-fortran/fortfront/tree/main/test/programs), with arrays, classes, input and output. Rejects the rest with a reason |

```text
source -> FortFront (Fortran) or src/c (C) -> intermediate representation -> machine code
```

The front end for Fortran is [FortFront](https://github.com/lazy-fortran/fortfront), the runtime library is
[fortrt](https://github.com/lazy-fortran/fortrt). [DESIGN.md](DESIGN.md) describes the target, [PLAN.md](PLAN.md) the steps and
[docs/ir.md](docs/ir.md) the intermediate representation.

## Build and test

On Linux x86-64 with gfortran, gcc and Python for the tests. FortFront and fortrt stand beside ffc and FortOS two folders above, or `FORTFRONT`, `FORTRT` and
`FORTOS` give their places. FortOS has to be built before.

```sh
make -j -O test
```

The compiler used until December 2026, with LIRIC as code generator, is in [ffc-archive](https://github.com/lazy-fortran/ffc-archive).

## License

MIT
