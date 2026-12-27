# Intermediate representation

One list of operations, produced from Fortran and from C, read by every output. As text it has one operation per line, `!` starts a comment.
[ir.f90](ir.f90) holds the table of all operations, [ir_text.f90](ir_text.f90) reads and writes the text.

```text
data x 4                     ! int x = 5; int next(int n) { return x + n; }
constant i32 5
end_data
procedure next 0
address x 0
load i32
parameter 0
load i32
add i32
return i32
end_procedure
```

Operations take their operands from a stack of values and put the result there. The first operand is put there first.

**Types:** `i8 i16 i32 i64 u8 u16 u32 u64 f32 f64`. An address is a `u64`. A value on the stack is always a number of its type: after `add u8`,
255 + 1 is 0. Constants of `f32` and `f64` are written as the integer with the same bits, those of `u64` from 2^63 as negative numbers.

| Operation | Operands | Result |
|---|---|---|
| `constant T n` | | n |
| `address NAME n`, `procedure_address NAME` | | address of data + n, of a procedure |
| `local n`, `parameter k` | | address of byte n of the local memory, of parameter k = 0, 1, ... |
| `load T` | address | value |
| `store T`, `assign T` | address, value | none, the value |
| `duplicate`, `discard` | value | value twice, none |
| `add subtract multiply divide remainder` `T` | a, b | rounded toward zero for integers. The smallest integer divided by -1 has no defined result |
| `and or xor shift_left shift_right` `T` | a, b | integers. `shift_right` keeps the sign of signed types |
| `negate T` | a | -a |
| `square_root T` | a | real types |
| `equal not_equal less less_equal greater greater_equal` `T` | a, b | `i32` 1 or 0 |
| `convert T U` | value of type T | the same as type U |
| `call NAME n T`, `call_address n T` | n values, then the address | value of type T, none without T |
| `return T` | value, none without T | |
| `copy_memory` | to, from, number of bytes | |
| `clear_memory` | address, number of bytes | |

**Parameters:** each takes 8 bytes, one behind the other. The first parameter is the last value before the call, so a procedure with a variable
number of them finds them all.

**Control:** `block`, `loop` and `if T` ... `else` ... `end` stand inside each other as in WebAssembly. `if` takes an `i32`. With a type, both parts leave a
value. `branch n` leaves the n-th block around it, from 0, or starts it again if it is a loop. `branch_if n` does so if its `i32` is not 0. For C there
are also `label l`, `jump l`, and `switch n` with `case NUMBER l` in the n lines behind it, in the order of the numbers. Without a fitting case the
next operation follows. A label stands where no value is on the stack.

**Units:** `procedure NAME n` ... `end_procedure` with n bytes of local memory. `data NAME n` ... `end_data` at a multiple of n, containing `constant`,
`zeros n` and addresses.

## Output for A2

[a2_output.f90](a2_output.f90) writes the language of [A2](https://github.com/lazy-fortran/standard/blob/main/docs/assembly.md), so A2 resolves all names and no
linker is needed. [program_start.a2](program_start.a2) stands in front of it and calls the procedure `start`. `ir_to_a2` translates the text form.

## Output for WebAssembly

[module_output.f90](module_output.f90) writes a module for the interface of [FortOS](https://github.com/lazy-fortran/fortos/tree/main/chain/webassembly).
`ir_to_module` translates the text form. The stack of values and the blocks are those of the intermediate representation.

| Part | In the module |
|---|---|
| integers up to 32 bits, larger ones, real numbers | `i32`, `i64`, `f32` and `f64` |
| addresses | `i64` with sizes as on Linux, shortened to 32 bits for each load and store |
| local memory and parameters | in memory, on a stack below `sp` |
| procedures | one type for all: no parameters, an `i64` as result. A call through an address of another type works as on a processor |
| `linux`, if the program calls it without having it | the import `linux` of FortOS, a number and six arguments, all `i64`. The module then offers `handle(procedure, signal)`, by which the system calls a handler |
| addresses of procedures | numbers from 2 on, because signals use 0 and 1 |
| labels, `jump`, `switch` | the smallest block around all jumps to its labels becomes a loop with a table of its parts. This includes jumps into loops |
| `save_place`, `restore_place` for `setjmp`, `longjmp` | an exception of WebAssembly 3.0, which the procedure with the place receives. Only modules that use them need a browser with it: Chrome 137, Firefox 131, Safari 18.4, Node 24.15 |

Data take at most 15 MB, so that the stack keeps at least 1 MB.

`make test` builds the compiler with F1 of FortOS and with gfortran, which have to write the same, and compares about 1,000 random operations and
60 expressions with values computed in Python, as machine code and as modules run by Node. The [C mode](c.md) has tests of its own.
