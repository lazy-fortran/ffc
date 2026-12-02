# Runtime ABI

This document records the current direct-session MVP ABI. It is an internal
compiler ABI for the current supported subset, not a stable external ABI.
Changes require matching executable tests and updates to
`docs/SUPPORT_CONTRACT.md`.

## Architecture status

`array_descriptor_t` in `docs/ARRAY_DESCRIPTOR_ABI.md` is the canonical array
representation for migrated runtime paths. New lowering must not introduce a
second array, section, pointer, assumed-shape, character-array, or polymorphic
descriptor convention. The remaining legacy paths are migration work, not
additional supported ABIs; each must be removed with an ownership/lifetime
oracle when its issue closes.

OPEN/CLOSE and file-unit WRITE lowering uses
`src/session_program_lowering_open_close.f90` with explicit interfaces in
`session_program_lowering_impl`. The `STATUS=` character-value contract and
unit-number resolution are described below.

## Stability Rule

Only the representations listed in this document are supported. Other values,
argument forms, descriptors, and runtime calls are unsupported until their issue
is closed with ABI documentation and executable tests.

## Program Entry

- `ffc` emits a native `main` function through LIRIC.
- `main` is declared `i32 main(i32 argc, ptr argv)`. The C runtime always
  passes argc/argv, so the parameters are present even when unused; they back
  the command-line argument intrinsics below.
- Falling off the end of `program main` returns zero.
- `stop <integer expression>` returns that integer expression as the process
  exit status.
- `command_argument_count()` lowers to `argc - 1` (argv(0) is the program
  name). `get_command_argument(i, value)` copies `argv(i)` into the
  fixed-length character variable `value` through the synthesized helper
  `.ffc.get_arg`, which uses `snprintf("%-*.*s", ...)` to blank-pad or truncate
  to the variable's declared length and rebinds the variable to the new buffer.
  Both are supported only in the main program; the optional `length`/`status`
  arguments and `get_command()` are not supported.

## Scalar Values

- `integer` values use LIRIC `i32` values.
- `real` values use LIRIC `f64` values.
- `logical` values use an `i32` representation: zero is false, nonzero is
  true. Printed logicals branch on that value and emit `T` or `F` (gfortran's
  list-directed ` T`/` F` once the separating blank is added).
- Scalar `character(len=N)` variables keep an `i8*` pointer to literal-backed
  storage plus the declared length `N` in the lowering symbol. Assignment from
  character literals stores exactly `N` characters by truncating long literals
  and blank-padding short literals. Assignment from a character expression
  (a variable, or a `trim`/`adjustl`/`adjustr`/`achar`/`repeat` result) copies
  `min(source length, N)` bytes into a fresh blank-filled `N`-byte buffer at
  runtime and rebinds the symbol to it, the same truncate/pad semantics with
  a runtime rather than compile-time-known source length. `==`, `/=`, `<`,
  `<=`, `>`, `>=` between character operands lower to a three-way compare
  (-1/0/1) over the blank-padded common length, then test that result against
  zero with the same predicate used for integer comparisons.
- The current lowerer keeps ordinary scalar symbols as SSA-like current values.

### Allocatable array descriptor

An `integer/real/logical, allocatable :: a(:)` or `a(:,:)` declaration lowers to
one canonical array descriptor, specified in full by `ARRAY_DESCRIPTOR_ABI.md`
(#336). The slot is a 200-byte, 8-byte-aligned record on the stack (or in
static storage for a module variable), zero-initialised at declaration. The
bespoke 40-byte `{data, lower1, upper1, lower2, upper2}` record it replaces is
gone; nothing reads or writes those offsets any more.

The descriptor records the element size and type code, so it is no longer
element-kind-agnostic. Element byte size is 4 for `integer`/`real(4)`/`logical`
and 8 for `real(8)`/`integer(8)`; logical occupies a 4-byte slot, matching the
fixed-array representation.

Field access happens only through the helpers in
`session_program_lowering_alloc_descriptor.f90`. The helpers are descendant
module procedures with explicit interfaces in the lowering implementation
module, so the byte offsets appear in exactly one implementation unit without
textual inclusion.

The base pointer stays at offset 0, so `base == 0` still marks the array
unallocated. What changed is that each dimension records
`(lower_bound, extent, stride_bytes)` rather than `(lower, upper)`. The upper
bound is not stored: it is recomputed as `lower + extent - 1`, so the shape has
a single representation.

`allocate(a(N))` (N a literal or runtime integer) calls `malloc(N*element_size)`,
stores the pointer at offset 0, and writes unit lower bounds, the requested
extents, and contiguous column-major byte strides
(`stride(1) = element_size`, `stride(d) = stride(d-1) * extent(d-1)`). It sets
the allocated, associated, owning, and contiguous flags.

`deallocate(a)` calls `free(base)` then returns the descriptor to the
unallocated state: null base, cleared flags, zero extents. The element size,
type, and rank survive, so a deallocated entity still describes what it can
hold. `free(NULL)` is a no-op, so deallocating an unallocated variable exits
cleanly rather than erroring (a deliberate divergence from the standard, which
makes it a runtime error), and a second `deallocate` frees nothing rather than
handing the same block to the deallocator twice.

`move_alloc(from, to)` copies the whole descriptor record and then clears
`from`. Ownership travels with the base pointer, so clearing frees nothing.

Because allocatable arrays and assumed-shape dummies now share this one layout,
an allocatable actual and the dummy it binds to agree on extents, on
column-major order, and on element addresses by construction rather than by
two representations happening to match.

Allocatable **components** of a derived type use an inline descriptor owned by
the containing instance. Intrinsic integer, real, and logical components of
rank one or two store `{data, extent1[, extent2]}` (16 or 24 bytes); the data
pointer is null until allocation and `size`/`allocated`/element access and
deallocation use the stored extents. This component descriptor is separate
from the canonical standalone array descriptor described above. Whole
component assignment, passing a rank-2 component as an actual, aliases,
unsupported kinds, and rank greater than two remain deliberate diagnostics.

Element access on an allocated 1-D allocatable is supported as an rvalue and an
assignment target. `a(i)` loads the base pointer and dimension 1's lower bound
at runtime, computes the element address as `base + (i - lower1) * stride`, and
emits a kind-typed load or store. No alloc/free happens inside element loops:
`allocate` once and index many. Bounds are not checked.

Whole-array constructor assignment (`a = [e1, e2, ...]`) is supported for 1-D
integer, real, and logical allocatables: it frees the old storage, reallocates
for the constructor's element count, and stores each element. Whole-array copy
from a separate rank-2 intrinsic allocatable (`a = b`) is also supported for
integer, real, and logical elements when both extents are runtime descriptor
values: the target is freed and reallocated, then a bounded column-major loop
copies all elements. Whole-array print (`print *, a`) is supported when the
most recent allocation extent is a compile-time constant; the print is
unrolled over that extent. A runtime-only extent leaves whole-array print
unsupported. Rank-2 allocatable expressions, components, aliases, global
descriptors, unsupported kinds, and higher-rank whole-array copies remain
unsupported. Only single-variable, default-lower-bound `allocate`/`deallocate`
are supported.

- Procedure reference arguments use LIRIC `alloca`/`load`/`store` slots at the
  call boundary.
- Scalar `abs`, `min`, and `max` intrinsics are supported for integer and real
  values. Integer-to-real `real()` conversion is supported. They lower inline
  through LIRIC scalar operations, comparisons, branch control, casts, and PHI
  values.

### Scalar pointer and target (#245 B3a)

A `target` local lives in a stable stack slot. On declaration, `ffc` emits an
`i32 alloca` for the slot and stores the initial value (zero) into it. The slot
address is recorded in the lowering symbol; reads and writes go through
`emit_i32_load`/`emit_i32_store` on that address, so any write to the target
is immediately visible through any pointer that shares the slot.

A `pointer` variable carries no separate storage. Instead, the lowering symbol
holds a copy of the target's slot address after pointer assignment. Three flags
track its state at compile time:

| Flag | Meaning |
|---|---|
| `is_pointer` | the variable was declared `pointer` |
| `has_address` / `is_reference` | an address is in scope; reads and writes dereference it |
| `is_associated` | the pointer is currently associated (not nullified) |

`p => t` copies the target's address operand into `p`'s lowering symbol and
sets all three flags. Subsequent reads of `p` emit `emit_i32_load` from that
address; writes emit `emit_i32_store` to the same slot, mutating `t`.

`nullify(p)` clears `has_address`, `is_reference`, and `is_associated` but
emits no code. `associated(p)` (one-argument form) is a compile-time boolean
derived from the `is_associated` flag; it folds to an `i32` immediate `0` or `1`.

This is a straight-line compile-time model. Re-pointing across a branch
(`if (cond) p => a; else p => b`) requires runtime pointer comparison; that
case is not yet supported.

### Two-argument ASSOCIATED (#245 B3c)

`associated(p, t)` returns true when `p` is associated and points to `t`.
In straight-line code `p => t` leaves both `p` and `t` sharing the same
address operand. The two-argument form checks whether `is_associated` is set
and whether the address payload stored in `p`'s symbol matches the address
payload of the named target. If so, it folds to `i32` immediate `1`; otherwise
`0`. No code is emitted; the comparison is entirely at compile time.

This covers the common single-block pattern. If `p` was pointed at a different
target in a preceding branch, the compile-time address payload may be stale and
the check is unsupported.

### Procedure pointers (#245 B3d)

A `procedure(...), pointer :: fp` declaration allocates one `ptr` alloca slot
on the stack. The slot holds the function address as an opaque pointer, zero on
entry. The lowering symbol records `is_proc_pointer = .true.` and
`value_kind = VALUE_PROC_PTR`.

`fp => my_func` writes the address of `my_func` into the slot with a
`ptr store`. The address is obtained through `lr_session_intern`, which returns
a symbol id for the function name, wrapped as a `global_operand`. `fp => null()`
clears `is_associated` on the symbol and emits no store.

A call through `fp` loads the slot with a `ptr load` to get the callee address,
then emits `LR_OP_CALL` with that loaded `ptr` vreg as the first operand
(indirect call). For a function result the return type follows the statically
resolved scalar interface: `i32` for integer, `f32` for default real, and
`f64` for `real(8)`; for a subroutine the return type is `void`. The argument
list is passed to the same reference-slot ABI used for direct contained-
procedure calls. The direct real(8) procedure-pointer slice requires one
same-unit target assignment outside control flow; unresolved, generic,
incompatible, and flow-sensitive targets are rejected rather than assigned an
ABI by guess.

The call site in the IR looks like:

```
%0 = ptr load <fp_alloca>          ; load function address
%1 = i32 call %0(arg1, arg2, ...)  ; indirect call through ptr
```

Re-pointing `fp` to a different function in a later statement replaces the slot
contents; the next call through `fp` picks up the new address.

## Derived Types

- The MVP derived-type layout supports only scalar integer components.
- Each scalar derived-type variable is stored as one LIRIC array alloca with
  `component_count` `i32` elements.
- Component order is source declaration order. Offset zero is the first
  declared component, offset one is the second component, and so on.
- Component assignment and reads use the same explicit storage operations as
  fixed-size arrays: alloca, aggregate GEP, `i32` store, and `i32` load.
- Constructors, inheritance, type parameters, type-bound procedures, nested
  derived types, derived type arrays, whole-derived assignment, and non-integer
  components have no ABI representation in this slice.

## Procedures

- The supported procedure slice is contained integer, real, and logical
  functions and subroutines with scalar parameters.
- Procedure parameters are currently lowered as LIRIC pointer parameters for
  integer, real, and logical arguments. Callers pass a reference slot; variable
  actual arguments are copied back after the call, and parameter assignment
  stores through the pointer.
- A scalar procedure dummy declared as `procedure(interface) :: p` is lowered
  as the same opaque callable-address parameter, including when `interface` is
  an `abstract interface` declared in the host or module scope. Calls through
  `p` use the statically declared scalar result and argument ABI; unsupported
  descriptor-bearing or polymorphic procedure signatures remain outside this
  slice.
- Function results are represented by assignment to the function result name.
- A contained function returning a whole derived value is emitted as a `void`
  function taking a hidden first pointer argument to the caller's result
  storage; the callee binds its result variable to that pointer and writes
  components through it, and `q = make_point()` passes `q`'s storage as the
  hidden argument (no copy). This mirrors the deferred-length character result
  ABI. The size is known at compile time, so no runtime allocation is needed.
- Subroutines return LIRIC `void`; explicit `CALL` statements emit `void` calls.
- Contained procedures use source names. Module procedures use
  `__<module>_MOD_<name>`, matching gfortran's symbol convention. A using unit
  loaded from `.fmod` calls that symbol as an external reference; the separately
  compiled module object supplies the definition.
- A character dummy argument, fixed-length (`character(len=N)`) or
  assumed-length (`character(len=*)`), is bound through the same stack
  {data pointer, i64 length} descriptor the caller builds for the actual
  (see "Deferred-length character" below). An assumed-length dummy reads
  both fields at each use, so `len`/`len_trim` see the caller's runtime
  length. A fixed-length dummy reads only the data pointer at binding time
  and keeps its own declared width N as a compile-time constant, so it sees
  exactly the first N bytes of a (possibly longer) actual, matching
  gfortran's fixed-length dummy association. Nonallocatable `intent(out)` and
  `intent(inout)` dummies assign into these borrowed bytes without replacing
  the data pointer or length. Short sources blank-pad to the dummy's width;
  long sources truncate, and a fixed dummy leaves the actual's remaining
  bytes untouched. The source is copied before modifying overlapping storage.
  A writable whole scalar actual is materialized into mutable storage before
  borrowing; an allocatable actual retains its length and ownership. Printing
  uses a temporary terminated copy of exactly the dummy's width, including for
  optional fixed-length dummies. Character function results are
  supported for the deferred-length (`character(len=:), allocatable`) case;
  see "Deferred-length character" below.
- Separate compilation covers module subroutines and integer functions whose
  dummies are supported by-reference integer, real, or logical scalars. General
  top-level external-procedure signatures remain outside this ABI slice.

### Alternate returns

Each `*` in a dummy argument list is a distinct positional alternate-return
slot, not a named dummy: it occupies no parameter position and takes no
argument. A subroutine that declares one or more `*` dummies carries one hidden
trailing `i32`-by-reference selector parameter, appended after the visible
pointer parameters and after any hidden assumed-shape extent arguments. `return
n` stores `n` into that slot and returns; a plain `RETURN` (or falling off the
end) leaves the slot untouched.

The caller allocates the selector slot, stores `0` into it, drops each `*label`
actual argument from the passed argument list, and passes the slot's address as
the trailing argument. After the call it loads the selector and branches to the
block of the `n`-th `*label` argument when the value is `n`; `0` (and any value
outside `1..n`) falls through to the statement after the `CALL`, as the standard
requires. Because the branch targets are statement labels, a call with
alternate-return arguments is lowered only inside a body that carries statement
labels. `return n` with `n` outside the declared slot count is rejected at
compile time.

### Assumed-shape runtime extent (W2)

A rank-1, rank-2, rank-3, or rank-4 assumed-shape dummy (`a(:)`, `a(:,:)`,
`a(:,:,:)`, or `a(:,:,:,:)`) whose actual has no compile-time-foldable shape
(an allocatable or runtime automatic actual) is passed through one borrowed
200-byte canonical array descriptor. The descriptor carries the base address,
rank, per-dimension lower bounds, extents, and byte strides; the callee loads
the active extents once at entry and reuses them for runtime addressing and
reductions. No hidden extent arguments are appended.

The existing whole-arena compile-time fold (a whole-array actual with a
literal or caller-scope-parameter extent) stays the fast path: it is tried
first, and only a dummy for which that fold fails takes the descriptor-driven
runtime path. The visible procedure signature remains one descriptor pointer
for each assumed-shape dummy in either case.

For a `class(*)` array actual, the existing reserved descriptor word carries
its intrinsic type identity: default integer, default real, `real(8)`, and
logical use distinct ids. `select type` therefore distinguishes the two real
kinds while narrowing the same borrowed array view. Ordinary array descriptors
keep the reserved word zero; the descriptor layout and procedure signature do
not change.

This slice covers, for a rank-1 or rank-2 runtime-extent dummy: `size(a)`
(no `dim`; rank-2 returns the product of both runtime extents), `size(a, d)`
and `ubound(a, d)` for each dimension, element read and write `a(i)` / `a(i, j)`
(rank-2 column-major addressing uses the runtime leading extent as the stride),
and a `do` loop bound by `size(a, d)`. `sum(a)`, `product(a)`, `maxval(a)`, and
`minval(a)` use a genuine runtime loop over default integer, `real`, and
`real(8)` elements. Scalar `any(a)` and `all(a)` over a logical mask use the
same loop and normalise each element to a logical 0/1 before OR/AND reduction.
A whole-array logical mask expression may also contain unary `.not.` (for
example, `any(.not. a)`); lowering evaluates the selected element and
materializes its inverse as the same normalized i32 logical value before the
reduction. This is an expression-lowering rule only and does not add a
descriptor field, hidden argument, or alternate calling convention.
A rank-3 runtime-extent assumed-shape dummy is admitted for scalar
`sum(a)`, `maxval(a)`, `minval(a)`, `count(a)`, `any(a)`, and `all(a)`; rank-4
runtime-extent dummies admit the same scalar reductions, and the loop
multiplies all active descriptor extents before traversing contiguous
column-major storage. Rank-4 `sum(a)` and `product(a)` use the same descriptor
loop, as do rank-4 `maxval(a)` and `minval(a)` for numeric elements; logical
reductions use the same rank-4 descriptor loop and normalize each logical
element before accumulating. Function (not subroutine) dummies,
array-section and
array-constructor actuals, and rank-2 whole-array
operations (`print a`, `a = b`, `matmul`, `transpose`) are not yet covered and
keep the pre-existing "assumed-shape dummy extent must come from a
whole-array actual of compile-time size" diagnostic (or the relevant
whole-array diagnostic).

A rank-1 section of a fixed, contiguous intrinsic rank-1 parent is the one
supported exception to that
restriction. The caller builds a borrowed canonical descriptor view whose base
is the first selected element, whose extent is the live section trip count,
and whose signed byte stride is the section stride times the element size.
Compile-time and runtime lower/upper bounds are supported, including a
runtime negative stride; a runtime stride is sign-extended and does not claim
contiguity. A runtime-bounded unit-stride view retains the contiguous flag.
The runtime stride must be nonzero; a zero runtime stride reports
`Fortran runtime error: Zero stride is not allowed` and exits with status 2.
The view never owns or frees the parent storage. Sections of allocatable,
pointer, runtime-shaped, descriptor-backed, or already-strided parents,
rank-2-and-higher sections, array constructors, derived-type runtime sections,
and unsupported actual/dummy kind combinations remain explicit refusals.
Forwarding a whole pointer or already-strided assumed-shape dummy to another
assumed-shape dummy is also refused until descriptor composition is implemented.
Side-effectful user-function calls in section bounds are refused until triplet
operands are lowered once and reused.
The independent differential and refusal oracle is
`test_session_array_section_descriptor_compiler`.

Scalar `norm2(a)` also admits rank-1 through rank-4 runtime automatic arrays
and assumed-shape real dummies. It walks the contiguous descriptor-backed
elements with a runtime loop, accumulates the sum of squares, and applies the
matching `sqrtf`/`sqrt` operation. The supported form is scalar `norm2(a)`;
DIM/KIND forms, integer and logical elements, and rank five or higher remain
explicit refusals.

`call obj%method(args)` (a type-bound subroutine call) inserts the passed-object
receiver ahead of the explicit `args` at the callee's passed-object dummy
position, so an explicit argument's call-site position is not its callee dummy
position whenever the callee has more than one dummy before that argument. The
hidden-extent lookup accounts for this: `prepare_reference_args` takes an
optional `self_position` (the receiver's 1-based dummy position) and maps each
call-site argument to its true dummy position before checking whether that
dummy needs a hidden extent, so an assumed-shape runtime-extent dummy reached
through a type-bound call resolves the correct actual.

### Genuine assumed-rank `RANK (1)` / `RANK (2)` / `RANK (3)` / `RANK (4)` slice

The narrow genuine assumed-rank boundary is descriptor-only and uses the
canonical `array_descriptor_t` in `ARRAY_DESCRIPTOR_ABI.md`. For a contained
scalar-element `REAL :: x(..)` dummy, a call with a whole rank-1, rank-2,
rank-3, or rank-4 REAL actual passes one pointer to a borrowed 200-byte
descriptor. The
descriptor carries the actual rank, element size and REAL type code, and each
active dimension's `lower_bound=1`, runtime `extent`, and byte `stride`. There
are no hidden rank or extent arguments and no bare data-pointer fallback.

The callee retains the descriptor pointer at entry. A single statically valid
matching `RANK (1)`, `RANK (2)`, `RANK (3)`, or `RANK (4)` arm loads base and
all active extents; rank 1 also uses the descriptor stride, while rank 2,
rank 3, and rank 4 use column-major linear element addressing. For rank 3 the
linear index is `i1 + (i2-1)*extent(1) + (i3-1)*extent(1)*extent(2)`; rank 4
adds `(i4-1)*extent(1)*extent(2)*extent(3)`, with the descriptor element-size
stride. The callee does not release or own the descriptor or its storage.
`RANK DEFAULT`, `RANK (*)`, scalar or rank-five-and-higher actuals,
dynamic shapes, sections/aliases (including pointers), global or owning
storage, non-REAL elements, unsupported or non-matching rank arms, and
ownership are named lowering refusals;
static-rank SELECT RANK continues to use its existing compile-time dispatch.

## Runtime Calls

- Each object prefixes its per-unit `.ffc.*` string, format, and character
  content globals with a hash of the output path. Objects compiled separately
  therefore keep distinct literals when linked into one executable.
- Scalar `print` lowers to external C `printf`/`snprintf` calls.
- List-directed record layout: one separating blank is written before every
  value. The first blank is the record's carriage control. No
  blank is written between two consecutive character values, so they print
  concatenated (matching gfortran). Each value field below carries no leading
  blank of its own; a trailing newline closes the record.
- The FortFront standard-example corpus checks stdout and exit status
  byte-for-byte against `gfortran -w` for every example gfortran accepts.
  Files gfortran rejects are counted as `NOREF` by the conformance runner and
  still must compile and run through ffc.
- The per-value format globals are:
  - integer/logical: `%11d` for integers. The field plus its leading separator
    blank reproduce gfortran's default list-directed `integer(4)` width of 12.
    `integer(8)` (width 22) is deferred. Logicals print `T`/`F` (the leading
    blank is the separator, so gfortran's ` T`/` F` is reproduced).
  - real: emitted through the synthesized helper `.ffc.print_real8` (see
    below), not a single `printf` format.
  - character: `%s`.
- `real(8)` list-directed output is produced by a helper function
  `.ffc.print_real8(double)` synthesized once into the module. It reproduces
  gfortran exactly: 17 significant digits, fixed (F) notation for a decimal
  exponent in `[-1, 16]` (right-justified in 20 columns, five trailing
  blanks) and exponential notation otherwise (one digit before the point, 16
  after, an uppercase `E`, a sign, a three-digit exponent, right-justified in
  25 columns). `Infinity`/`-Infinity`/`NaN` are printed for non-finite values.
  The helper builds the digits with `snprintf("%.16e", ...)`, reads the
  decimal exponent with `atoi`, and formats the field accordingly. ffc lowers
  every Fortran `real` as `real(8)`, so `real(4)` literals also use this form;
  a kind-parametrised format is deferred until ffc lowers `real(4)` distinctly.
- Character literal print passes a pointer to a null-terminated global byte
  array to `printf`. Scalar character variable print passes a pointer to a
  global byte array containing the fixed-length value followed by a null
  terminator. The C `printf` shim consumes the terminator, not an explicit
  length argument.
- Object output may contain unresolved references such as `printf`; final
  linking is responsible for resolving the C runtime.
- This `printf`/`snprintf` path is the supported scalar I/O surface. Internal
  I/O and formatted `write` to file units are owned by later issues.

### Formatted print

`print fmt, items` with a literal format string lowers to direct `printf`
calls that honour the format, with no list-directed leading blank and one
record newline at the end. The supported edit-descriptor subset includes:

- `I0` maps to `%d`, `Iw` to `%wd` (for example `I5` is `%5d`).
- `A` maps to `%s`; `Aw` maps to `%ws`. Character items pass a pointer to a
  null-terminated buffer, so `%s` prints the variable's full declared width.
- Compound literal formats made from `I`, `X`, and `F` descriptors are
  supported on stdout. `X` emits blanks. `F w.d` lowers through `snprintf`
  into a temporary buffer, then prints that buffer as a string field.
- Repeat counts and reversion are still limited. `A` remains single-descriptor
  only in formatted `print`, and unsupported descriptors still fail with a
  diagnostic.

`print *, ...` remains the list-directed path described above.

### Internal write

`write (buf, fmt) value`, where `buf` is a fixed-length character variable and
`fmt` is a literal single edit descriptor (`I0`/`Iw`/`A`), formats the value
into `buf` and blank-pads it to the declared length. It uses two `snprintf`
calls: the first formats the field (`%d`/`%wd`/`%s`) into a temporary, the
second writes `%-*.*s` (left-justify, blank-pad and truncate to the buffer
length) into the variable's storage, which is then rebound to that buffer.
Single value only; compound formats and write-to-file-unit are not supported.

### Internal read

`read (buf, fmt) value`, where `buf` is a character variable and `fmt` is a
literal integer descriptor (`I0`/`Iw`), parses an integer from `buf` with
`sscanf(buf, "%d", &slot)` into a stack slot, then loads it into the integer
target. Integer scalar targets only; real/character reads and read-from-file
are rejected.

## Deferred-length character

The canonical runtime descriptor for new character interfaces is specified in
`CHARACTER_DESCRIPTOR_ABI.md`. Current lowering paths use the following
16-byte representation until their descriptor migration issues land.

A `character(len=:), allocatable` variable (and the `character(:), allocatable`
synonym) is a 16-byte descriptor split across two 8-byte stack slots:

```
data    : i8*   heap pointer, 0 when unallocated
length  : i64   current length in bytes, 0 when unallocated
```

- The two slots are stack allocas. On declaration both fields are zeroed, so
  an unallocated descriptor reads as `data == 0, length == 0`.
- Length is bytes (ASCII for now), not codepoints.
- Assignment and concatenation allocate the result (`malloc` for a function
  result that escapes its scope, otherwise a stack buffer), write the bytes
  plus a trailing null, and store the new pointer and length into the
  descriptor.
- The same descriptor shape backs an allocatable character function result
  and a deferred-length dummy passed by reference.
- Storage for a local deferred-length character is chosen so scope exit needs
  no explicit free: a literal assignment points `data` at a static global, and
  a concatenation result is a stack buffer. Only a deferred-length function
  result that must outlive its frame is `malloc`'d, and its owner is the
  caller. Because a local never owns heap memory, no `free` is emitted at
  scope exit and an unallocated descriptor is never freed.

For the current contained character-result path, the canonical
CHARACTER_DESCRIPTOR_ABI record is passed as a hidden leading result argument.
When a result uses heap storage, the callee marks that record as
CHARACTER_STORAGE_OWNED and the caller adopts the record for a deferred
destination. Statement cleanup must not release an adopted result; a temporary
that is only printed, concatenated, or copied into a fixed-width destination
remains statement-owned and is released after its last use. This transfer is
covered by test_session_runtime_character_result_compiler, including an
explicit deallocate and an independent Valgrind check.

Deferred character assignment has an additional lowering-order contract. A
contained character-result transfer must remain first, and an explicit
deferred `//` assignment must be dispatched before the broad character
expression classifier: that classifier also recognizes concatenation through
`is_character_concat_actual`. Otherwise a runtime-length expression such as
`character(len=len(name)+7) :: s; s = "Hello, " // name` is materialized by
the generic path before the destination length and ownership path can run.
The compiler/API oracle
`test_session_runtime_length_expression_character_result_compiler` checks
both the exact `LEN`/bytes and independent Valgrind ownership behavior.

## Derived-type info

Each `type ... end type` definition emits a compile-time constant describing
the type, the foundation for polymorphic dispatch (`select type`). It is a
compiler-private layout, not a Fortran-visible type.

```
struct ffc_type_info_t {
    i64   size_bytes;  // storage size (each component is a 4-byte i32 slot)
    void *vtable;      // the type's vtable, null without bindings
    const ffc_type_info_t *parent;  // parent type's info, null without one
};
```

The instance is a 24-byte, 8-byte-aligned const global named
`__ffc_type_info_<encoded canonical identity>` for module-defined types and
`__ffc_type_info_<encoded typename>` for program-local types. The encoding is
self-delimiting: it starts with `h` and represents every source byte as two
lowercase hexadecimal digits. Thus underscores and the `::` identity
separator cannot become token boundaries, so legal module/type names cannot
collide at link time. Only the unit that defines the type emits it; other
units reference it by name.

A type's **identity** is the byte offset of its `ffc_type_info_t` from
`__ffc_type_anchor`, a weak 8-byte global that every object defines and the
linker merges into one. Both are link-time addresses, so separately compiled
units agree on every identity. Identity `0` means "no type". Type infos are
8-byte aligned, so an identity is a multiple of 8 and never equals one of the
odd or non-multiple-of-8 intrinsic `class(*)` ids (1000001 to 1000004).
The type info of identity `i` is at `&__ffc_type_anchor + i`.

## Scalar class descriptor

A polymorphic scalar (`class(t)` dummy, local, or allocatable) is described by
one 32-byte, 8-byte-aligned descriptor. It is the single canonical convention
for scalar polymorphism; no lowering path may invent a competing one. The
Fortran-side definition and its accessors live in
`src/ffc_polymorphic_descriptor.f90`.

```
struct ffc_polymorphic_descriptor_t {
    i8*  data;           // offset  0: address of the value's storage
    i64  declared_type;  // offset  8: declared type identity
    i64  dynamic_type;   // offset 16: dynamic type identity
    i32  ownership;      // offset 24: 0 none, 1 borrowed, 2 owned
};                       // 32 bytes total (4 bytes tail padding)
```

- Both are type identities as defined under "Derived-type info". They are
  only compared for equality or used to locate the type info. Identity `0`
  means "no type": a null descriptor reads as
  `data == 0, declared_type == 0, dynamic_type == 0, ownership == 0`.
- `declared_type` is the type written in the declaration and never changes for
  a given entity. `dynamic_type` is the type of the value currently stored and
  is what `select type` and type-bound dispatch consult. They are equal for a
  base value and differ exactly when the value is an extension.
- A descriptor with a null `data` address but an associated `dynamic_type` is
  invalid and is rejected when the descriptor is built; an unallocated or
  unassociated class entity is the fully null descriptor instead.
- `ownership` records who frees `data`. A class dummy borrows its actual
  argument's storage: the callee never frees it and the storage outlives the
  call. An allocatable class value owns its storage; releasing the descriptor
  yields the address to free exactly once and resets the descriptor, so a
  borrowed or already released descriptor yields a null address and no double
  free is possible.
- The descriptor never aliases the value: `data` points at storage held
  elsewhere, and copying a descriptor copies a reference, never the value.

## Type-bound dispatch vtables

Each derived type with type-bound bindings emits one const global,
`__ffc_vtable_<encoded canonical identity>`, holding one 8-byte code address
per binding slot. The same injective encoding as type-info globals prevents
distinct separately compiled types from colliding.
Slot `k` is the `k`-th binding of the type in declaration order, counting
inherited bindings first: an extension copies its parent's slots in order and
an override replaces the target of the slot it overrides, so slot `k` names the
same binding in a type and in every extension of it. A slot whose
implementation is not defined in the current compilation unit stays null rather
than emitting an undefined relocation. The type's `ffc_type_info_t.vtable`
points at it.

Dispatch through a polymorphic receiver is therefore

```
info = (ffc_type_info_t *)((char *)&__ffc_type_anchor + descriptor.dynamic_type);
callee = info->vtable[slot - 1];
```

Both loads read const, linker-initialised data; neither writes memory nor
aliases the receiver's storage. A receiver whose dynamic type is fixed at compile
time (a `type(t)` entity) keeps a direct call: its dynamic type is its declared
type by definition, so the vtable would only re-derive a known answer.

## Dynamic type size

Allocating a class value whose dynamic type is only known at run time reads its
concrete size from `ffc_type_info_t.size_bytes` of that type, so the storage is
the dynamic type's whole layout and not the declared type's prefix.

## Scalar class allocatables

A `class(t), allocatable` scalar owns one class descriptor in its frame — the
same 32-byte descriptor above, no separate convention. Unallocated is the null
descriptor with `declared_type` already filled in and `data == 0`,
`dynamic_type == 0`, `ownership == 0`.

`ALLOCATE` picks the concrete dynamic type — from `SOURCE=` (the source's own
dynamic type, loaded from its descriptor when the source is itself
polymorphic), from an explicit type-spec, or the declared type — allocates that
type's exact size, copies the whole source value for `SOURCE=`, and stores
`data`, `dynamic_type`, and `ownership = 2 (owned)`.

`DEALLOCATE` finalizes the value, frees the storage once, and resets the
descriptor to null, so the released address is no longer reachable and
ownership is given up exactly once. The type-compatibility rule of F2018 C946
is enforced at compile time: a `SOURCE=` or type-spec type must be the declared
type or an extension of it.

Because this is the same descriptor a class dummy receives, `SELECT TYPE` and
type-bound dispatch consult it with no path of their own.

## Module artefact format

`ffc -c <source>.f90` writes one `<modulename>.fmod` next to the object file
for each module the source defines. The file records the module's exported
interface so a later unit can resolve `use <module>` without the source. It is
a line-oriented subset of TOML, with no source locations or comments.

```toml
[module]
name = "shapes"
ffc_version = "0.1.0"
fmod_schema = 14

[[parameter]]
name = "max_pts"
kind = "integer"
value = 10

[[derived_type]]
name = "point_t"
canonical_name = "point_t"
canonical_identity = "shapes::point_t"
components = [
    { name = "x", kind = "integer" },
    { name = "y", kind = "integer" },
]
```

- `[module]` carries the module name, the emitting `ffc` version, and the
  mandatory `fmod_schema`. Writers and readers use schema 14. Missing, old,
  and unknown schema values are rejected with a request to recompile the
  module.
- Each `[[parameter]]` is a named constant: `name`, `kind` (the normalised
  scalar type token), and the literal `value`.
- Each `[[derived_type]]` is a type definition with its `components`, each a
  `{ name, kind }` pair. `canonical_name` identifies the defining type when a
  public module re-exports it under a local alias; local declarations set it
  equal to `name`. `canonical_identity` adds the defining module, preventing
  unrelated same-named types from being merged. Allocatable array components
  additionally record `alloc_rank` (1 or 2).
- Each `[[variable]]` records a module variable's Fortran `name`, scalar `kind`,
  and optional mangled `c_name`.
- Each `[[procedure]]` records an exportable module procedure's `name`, result
  `kind` (or `subroutine`), `nargs`, and space-separated scalar `arg_kinds`.
- Each `[[generic]]` records a generic `name` and the space-separated specific
  procedure names it resolves to.
- `kind` is `integer`, `real`, `logical`, `character`, or `type(<name>)`.
- A later unit reads these tables on `use`, emits external references to module
  variables and mangled procedures, and links them against the module object.
  `use, only:` names and rename targets are validated against the records; a
  local rename keeps the recorded remote name for storage and linkage.

## Runtime delivery

`runtime/ffc_runtime.c` is the single source of truth for the ffc runtime.
Every entry point defined there is listed in `ffc_runtime_link`'s
`FFC_RUNTIME_SYMBOLS` and documented under [Runtime entry points](#runtime-entry-points)
below. Two independent consumers read that file.

### Linked into every emitted executable

This is how a compiled program gets its runtime, and the only mechanism the
lowerer may rely on.

`src/ffc_runtime_source.f90` embeds `runtime/ffc_runtime.c` verbatim in the
compiler binary; regenerate it with `scripts/generate_runtime_source.sh` after
every edit to the C file. At link time `ffc_runtime_link` materialises the
embedded source into a content-addressed file under `TMPDIR` and passes it to
`lr_session_emit_exe_objects`, which hands it to the same system C compiler
that already performs the link. Every executable `ffc` emits therefore carries
a definition of every runtime entry point.

The contract this fixes (issue #565):

- **Unconditional.** There is no environment variable, no artifact to install,
  and no discovery step. An executable is never emitted without its runtime.
- **No inline fallback.** The lowerer emits calls to runtime symbols and
  nothing else. The parallel path that synthesised the same entry points
  inline is retired; ROADMAP Chunk 3 forbids reintroducing it.
- **Mismatch is impossible by construction.** The runtime that gets linked is
  the one compiled into the running compiler, so a compiler and its runtime
  cannot drift apart, and there is no stale installed copy to pick up.
- **Failure is loud.** When the runtime cannot be materialised, lowering fails
  with a named error and emits nothing. It never silently produces a binary
  that dies with `undefined symbol` at run time.
- **Object output is unaffected.** `ffc -c` leaves runtime symbols undefined
  in the object, to be resolved by the link that consumes it.

`test_runtime_link_compiler` is the oracle: it checks that a normally compiled
program's symbol table defines the runtime entry points, that the linked
runtime is callable, that every declared symbol is really defined by the
embedded source, and that the embedded source is byte-identical to
`runtime/ffc_runtime.c`.

### Packaged into LIRIC runtime archives

The standalone CMake project in `runtime/` also packages the same file for
sessions that resolve runtime calls without a system linker.
`runtime/ffc_runtime.c` is compiled to LLVM bitcode with `clang -emit-llvm -c`,
and `liric_runtime_archive` packages that bitcode once per backend.
`install_runtime_archive` reads and installs one; the artifact directory is an
explicit argument, and a missing, unreadable, or backend-mismatched archive is
an error. It is not on the executable-emission path.

### Artifact names

Archives are written to a target-qualified directory,
`<build>/artifacts/<target>/`, so archives for different targets never
collide. Within it the names are:

| Backend | Artifact |
|---|---|
| isel | `ffc-runtime-v2-isel.lrarch` |
| llvm | `ffc-runtime-v2-llvm.lrarch` (only when LLVM is available) |

`v2` is the artifact naming version. It is bumped when the artifact layout or
the packaged payload contract changes, and is independent of the LIRIC archive
format version recorded inside each file.

The `llvm` artifact is produced only when the configuration opts in with
`-DFFC_RUNTIME_ENABLE_LLVM=ON` and the LIRIC build exposes the LLVM backend, so
a LIRIC build without LLVM never silently omits a requested artifact.

### Archive format

Each file is a LIRIC runtime archive. Its header is the 8-byte magic
`LRARCH1\0`, then little-endian `u32` format version, `u32` backend code,
`u32` target-name length, `u64` IR text length, and `u64` blob-package length.
The current format version is 2. The backend code is the LIRIC session backend
enumerator: 1 for isel, 3 for LLVM. Because the backend is
recorded in the file, two archives built for different backends are never
byte-identical.

### Payload

The archive carries the runtime's LIRIC IR text plus a compiled blob package,
built from the same `runtime/ffc_runtime.c` that is linked into executables.

### Runtime entry points

The complete runtime ABI. Adding an entry point means editing
`runtime/ffc_runtime.c`, regenerating the embedding, adding the symbol to
`FFC_RUNTIME_SYMBOLS`, and adding it here in the same change.

| Symbol | Signature | Contract |
|---|---|---|
| `_ffc_runtime_probe` | `int _ffc_runtime_probe(void)` | Returns 42. Lets a consumer confirm end to end that the runtime it linked or loaded really resolves. |
| `_ffc_unit_newunit` | `int _ffc_unit_newunit(void)` | Lowest free unit at or above 1000, above anything a program names explicitly. Returns -1 and sets status 5005 when none is free. |
| `_ffc_unit_open` | `int _ffc_unit_open(int unit, const char *path, int path_len, const char *status)` | Connects `unit`. `path_len` is the byte count of the Fortran `FILE=` value, whose trailing blanks are padding and are trimmed here. `status` is the current Fortran `STATUS=` character value; comparison is case-insensitive and ignores fixed-length trailing blanks. A null, empty, or all-blank `path`, or `status` `scratch`, connects a temporary file removed on close. |
| `_ffc_unit_is_open` | `int _ffc_unit_is_open(int unit)` | 1 when the unit is connected, 0 otherwise. Never fails. |
| `_ffc_unit_file` | `FILE *_ffc_unit_file(int unit)` | The stream behind a unit, connecting an unopened numeric unit to `fort.<N>` on first use with **write intent**, so the default file is truncated (`fopen` `"w+"`), matching gfortran when a WRITE makes the connection. NULL only when the unit is unusable. |
| `_ffc_unit_file_read` | `FILE *_ffc_unit_file_read(int unit)` | Read-intent twin of `_ffc_unit_file`: connects the unopened numeric unit to `fort.<N>` with `fopen` `"r+"`, which **never truncates**, and creates the file empty when it is absent so the read reaches end of file instead of failing to open. Every READ lowers to this; a READ that used `_ffc_unit_file` would destroy the very bytes it came for. |
| `_ffc_unit_rewind` | `int _ffc_unit_rewind(int unit)` | Repositions to the first record. |
| `_ffc_unit_close` | `int _ffc_unit_close(int unit)` | Disconnects the unit with the default `STATUS='KEEP'`. Succeeds on a unit that is not connected. |
| `_ffc_unit_close_status` | `int _ffc_unit_close_status(int unit, const char *status)` | Disconnects the unit, removing a named file for `STATUS='DELETE'`; succeeds on an unconnected unit. |
| `_ffc_inquire_file_size` | `long long _ffc_inquire_file_size(const char *path)` | Returns the filesystem byte size, or -1 when `path` cannot be stat'ed. |
| `_ffc_inquire_unit_size` | `long long _ffc_inquire_unit_size(int unit)` | Flushes and returns the connected stream's byte size while restoring its position, or -1 when the unit is unusable or not seekable. |
| `_ffc_unit_status` | `int _ffc_unit_status(void)` | Status of the most recent unit operation. |
| `_ffc_random_seed_size` | `int _ffc_random_seed_size(void)` | Size of the seed array `RANDOM_SEED(SIZE=)` reports. The generator behind `RANDOM_NUMBER` has one integer of state, so this is 1. |
| `_ffc_random_seed_put` | `void _ffc_random_seed_put(const int *seed)` | `RANDOM_SEED(PUT=)`. Restarts the generator from `seed[0]`, so an identical PUT replays an identical sequence. Null is ignored. |
| `_ffc_random_seed_get` | `void _ffc_random_seed_get(int *seed)` | `RANDOM_SEED(GET=)`. Writes the current seed into `seed[0]`. Null is ignored. |
| `_ffc_random_seed_default` | `void _ffc_random_seed_default(void)` | Argument-less `RANDOM_SEED()`. Resets the generator to the processor's default seed, which repeats across runs (permitted by F2018 16.9.155). |
| `_ffc_cmath4`, `_ffc_cmath8` | `float _ffc_cmath4(int op, int part, float re, float im)`, `double _ffc_cmath8(int op, int part, double re, double im)` | Component `part` (0 real, 1 imaginary) of the elemental complex intrinsic `op` (1 SIN, 2 COS, 3 TAN, 4 EXP, 5 LOG, 6 SQRT, 7 SINH, 8 COSH, 9 TANH, 10 ASIN, 11 ACOS, 12 ATAN, 13 ASINH, 14 ACOSH, 15 ATANH) of `re + i*im`, computed with the C99 `<complex.h>` function of that precision. |

### File-unit state (#396)

The runtime owns file-unit state: which units are connected, the `FILE*`
behind each, and the status of the last operation. It is per process and keyed
by the unit number the program computes at run time, so a unit opened inside a
procedure is still connected after that procedure returns. Before #396 the
compiler emitted one stack slot per unit inside the function that opened it,
which scoped a connection to a lowered function.

Units run from 0 through 2048. `NEWUNIT=` allocates from 1000 upwards and
releases the number on `CLOSE`.

Status codes are stable. They are the values `IOSTAT=` reports:

| Code | Meaning |
|---|---|
| 0 | success |
| 5001 | unit number outside the supported range |
| 5002 | operation on a unit that is not connected |
| 5003 | `OPEN` on a unit that is already connected |
| 5004 | the file could not be opened |
| 5005 | no free unit left for `NEWUNIT=` |
| 5007 | invalid `CLOSE(STATUS=...)` value |

### Scalar formatted output (#423)

Scalar output goes through the runtime. The compiler decides the unit and the
C conversion descriptor its edit descriptor implies; the runtime owns the
stream lookup, the conversion, and the status. Output bytes are unchanged from
the `printf` calls these replaced.

Scalar output calls have a fixed-arity ABI. Decimal and character conversions
select an entry point per scalar type at compile time; BOZ conversion carries
the resolved integer storage width and radix explicitly. `_ffc_write_text`
carries record text with nothing to convert: the list-directed separating
blank and the record terminator.

Each returns 0, or the unit status when the unit is unusable, or 5006 when the
conversion fails.

| Symbol | Signature |
|---|---|
| `_ffc_write_i32` | `int _ffc_write_i32(int unit, const char *fmt, int value)` |
| `_ffc_write_i64` | `int _ffc_write_i64(int unit, const char *fmt, long long value)` |
| `_ffc_write_boz` | `int _ffc_write_boz(int unit, int radix, int width, int minimum, int bits, long long value)` |
| `_ffc_write_f64` | `int _ffc_write_f64(int unit, const char *fmt, double value)` |
| `_ffc_write_str` | `int _ffc_write_str(int unit, const char *fmt, const char *value)` |
| `_ffc_write_text` | `int _ffc_write_text(int unit, const char *text)` |

`INTEGER(1)` and `INTEGER(2)` widen to `i32` before the call, as they did for
`printf`. Logical and character scalars use `_ffc_write_i32` and
`_ffc_write_str`. Complex output, list-directed input, NAMELIST, and internal
I/O still use their established paths; they are named by their own issues.

`_ffc_write_boz` writes an integer storage bit pattern in radix 2, 8, or 16
for stdout `B`, `O`, and `Z` descriptors. `bits` is 8, 16, 32, or 64 and
preserves the declared integer kind after widening the argument to `i64`.
The runtime masks narrow patterns, uses uppercase hexadecimal digits, pads
with blanks and minimum-count zeros, and emits width-many stars on overflow.
Zero width chooses the smallest field; zero with a zero minimum digit count
uses a blank field (one blank when width is zero). The call is fixed-arity.

### Unformatted transfer

An unformatted `READ` or `WRITE` moves the internal representation of its items
(F2018 12.3.3, 12.6.4.5.3). On a sequential unit each statement is one record
framed by 4-byte length markers before and after its data, which is gfortran's
layout, so files are exchangeable with gfortran. `ACCESS='STREAM'` has no
framing. An input list longer than its record fails with status 5016, and end
of file gives -1.

| Symbol | Signature | Contract |
|---|---|---|
| `_ffc_unit_set_stream` | `void _ffc_unit_set_stream(int unit)` | Records `ACCESS='STREAM'` from `OPEN`. |
| `_ffc_uf_begin` | `void _ffc_uf_begin(int unit, int write, int handles)` | Starts a transfer. A sequential `READ` reads its whole record here. `handles` as for `_ffc_rd_begin`. |
| `_ffc_uf_item` | `void _ffc_uf_item(void *p, long long n)` | `n` bytes at `p`, appended to the output record or taken from the input record. |
| `_ffc_uf_end` | `int _ffc_uf_end(void)` | Writes the framed output record and returns the status. |

### Formatted transfer

Formatted `PRINT` and `WRITE` statements interpret their format at run time
(F2018 13), so a character constant, a `FORMAT` statement and a character
variable format behave alike. A statement emits one begin call, one call per
output item in list order and one end call. Transfers nest, so an output item
may call a function that performs its own internal `WRITE`. A malformed run-time
format or an item whose type does not match its edit descriptor writes a
`Fortran runtime error:` line to stderr and exits with status 2.

| Symbol | Signature | Contract |
|---|---|---|
| `_ffc_fmt_begin` | `void _ffc_fmt_begin(int unit, const char *fmt, long long fmt_len, int advance)` | Starts output to an external unit. `advance` 0 leaves the last record open (`ADVANCE='NO'`). The unit's `SIGN=` mode applies. |
| `_ffc_fmt_begin_internal` | `void _ffc_fmt_begin_internal(char *buf, long long reclen, long long nrec, const char *fmt, long long fmt_len)` | Starts output to an internal file of `nrec` records of `reclen` characters. Each written record is blank padded. |
| `_ffc_fmt_int` | `void _ffc_fmt_int(long long v, int kind)` | Integer item of `kind` bytes. B, O and Z editing use the storage bit pattern of that kind. |
| `_ffc_fmt_real` | `void _ffc_fmt_real(double v, int kind)` | Real item of `kind` 4 or 8. |
| `_ffc_fmt_complex` | `void _ffc_fmt_complex(double re, double im, int kind)` | Complex item, edited as two reals. |
| `_ffc_fmt_logical` | `void _ffc_fmt_logical(int v)` | Logical item, true when nonzero. |
| `_ffc_fmt_char` | `void _ffc_fmt_char(const char *s, long long len)` | Character item. |
| `_ffc_fmt_end` | `int _ffc_fmt_end(void)` | Runs the remaining control edit descriptors up to the next data edit descriptor, colon or end of format, ends the record and returns the I/O status. |
| `_ffc_unit_set_sign` | `void _ffc_unit_set_sign(int unit, int plus)` | Records `SIGN='PLUS'` (1) or `SUPPRESS`/`PROCESSOR_DEFINED` (0) from `OPEN`. |

A NULL `fmt` with `fmt_len` -1 selects list-directed output in gfortran's
layout: a blank starts each record and separates items except two adjacent
character items, integers are right-justified in 4, 6, 11 or 20 columns by
kind, and reals take 9 or 17 significant digits in 16 or 25 columns, in F form
for exponents 0 to the digit count and in 1P E form otherwise.

Formatted and list-directed `READ` (F2018 13.7, 13.10.3) use the same format
interpreter on whole records. Records shorter than a field are blank padded
(`PAD='YES'`). List-directed input accepts value separators, null values, `r*c`
and `r*` repeats, a terminating slash, quoted character constants that may span
records, and parenthesized complex constants. After an error or end of file the
remaining items keep their values.

| Symbol | Signature | Contract |
|---|---|---|
| `_ffc_rd_begin` | `void _ffc_rd_begin(int unit, const char *fmt, long long fmt_len, int handles)` | Starts input from an external unit and reads its first record. NULL `fmt` with length -1 is list-directed. `handles` is nonzero when the statement has `IOSTAT=`, `END=` or `ERR=`, otherwise `_ffc_rd_end` stops the program on an error or end of file. |
| `_ffc_rd_begin_internal` | `void _ffc_rd_begin_internal(const char *buf, long long reclen, long long nrec, const char *fmt, long long fmt_len, int handles)` | Starts input from an internal file of `nrec` records of `reclen` characters. |
| `_ffc_rd_int` | `void _ffc_rd_int(void *p, int kind)` | Integer item of `kind` bytes at `p`. I, B, O, Z and G editing. |
| `_ffc_rd_real` | `void _ffc_rd_real(void *p, int kind)` | Real item of `kind` 4 or 8. Without a decimal point the last `d` digits are the fraction, and without an exponent the scale factor applies. |
| `_ffc_rd_complex` | `void _ffc_rd_complex(void *p, int kind)` | Complex item, two reals of `kind` bytes each. |
| `_ffc_rd_logical` | `void _ffc_rd_logical(void *p, int kind)` | Logical item stored as 1 or 0 in `kind` bytes. |
| `_ffc_rd_char` | `void _ffc_rd_char(char *p, long long len)` | Character item of length `len`, blank padded. Under `Aw` with `w > len` the rightmost `len` characters are kept. |
| `_ffc_fmt_array` | `void _ffc_fmt_array(const void *p, long long n, int type, int kind)` | `n` contiguous output items at `p`. `type` is 0 integer, 1 real, 2 logical, 3 complex, each element `kind` bytes (twice that for complex). |
| `_ffc_fmt_char_array` | `void _ffc_fmt_char_array(const char *p, long long n, long long len)` | `n` contiguous character output items of length `len`. |
| `_ffc_rd_array` | `void _ffc_rd_array(void *p, long long n, int type, int kind)` | `n` contiguous input items, typed as for `_ffc_fmt_array`. |
| `_ffc_rd_char_array` | `void _ffc_rd_char_array(char *p, long long n, long long len)` | `n` contiguous character input items of length `len`. |
| `_ffc_rd_end` | `int _ffc_rd_end(void)` | Runs trailing control edit descriptors and returns the status: 0, -1 at end of file or 5010 for a value that does not convert. |

### Preconnected units

Unit 5 is standard input, unit 6 standard output, and unit 0 standard error.
They are never opened as `fort.<N>` and never closed, and `OPEN` on one of
them without `FILE=` reconfigures the existing connection rather than
replacing it, so `open(6, sign='plus')` keeps writing to standard output.

### IOSTAT= and IOMSG= (#427)

Fortran reports I/O outcome through `IOSTAT=` and `IOMSG=`. The classes are
fixed by the standard and by what programs test for:

| IOSTAT | Meaning |
|---|---|
| 0 | success |
| -1 | end of file (gfortran's `IOSTAT_END`) |
| -2 | end of record (gfortran's `IOSTAT_EOR`) |
| > 0 | an error; the unit status codes above |

| Symbol | Signature | Contract |
|---|---|---|
| `_ffc_iostat` | `int _ffc_iostat(void)` | Fortran status of the most recent I/O operation. |
| `_ffc_iostat_set_end` | `void _ffc_iostat_set_end(void)` | Record an end-of-file condition. |
| `_ffc_iostat_clear` | `void _ffc_iostat_clear(void)` | Record success. |
| `_ffc_stdin_require_data` | `void _ffc_stdin_require_data(void)` | Fatal on exhausted stdin: writes `Fortran runtime error: End of file` to stderr and `exit(2)`, matching gfortran. `read(*, *)` lowers to `scanf`, which signals exhaustion by **returning** EOF rather than through a `FILE*` the lowering can inspect, and that return value was discarded, so an exhausted stdin printed an uninitialized value and exited 0. The lowering emits this only when the READ carries no `end=`, no `err=` **and** no `iostat=`, because this path emits no branch to an `end=` label and must not hijack a handler that exists. Delivery of `end=`/`iostat=` on stdin remains open and needs a real branch, not this helper. Reports no line number rather than inventing one. |
| `_ffc_iomsg` | `void _ffc_iomsg(char *dest, int len)` | Message for the recorded status. |

`_ffc_iomsg` writes with Fortran character assignment semantics: the text is
truncated to `len` and the remainder blank filled. It writes exactly `len`
characters plus a terminating NUL, so `dest` must have room for `len + 1` —
the compiler's character values are NUL-terminated buffers of the declared
length. After a successful operation the destination is left all blanks rather
than untouched, so it is always defined; the standard defines `IOMSG=` only
when an error or end-of-file condition occurs.

`OPEN`'s own return value is its `IOSTAT=`. A file `WRITE` and a `READ` report
the runtime's record of the operation. A `READ` that reaches end of file
records it in the runtime as well, so `IOSTAT=` and `IOMSG=` describe the same
condition rather than being derived independently.

`IOSTAT=` targets must be default integers and `IOMSG=` targets character
variables with a declared length; both are rejected with a named diagnostic
otherwise.

### Descriptor storage allocation (#428)

Allocatable arrays and deferred-length characters reached `malloc` and `free`
directly from emitted code, so every size computation, every overflow check,
and every ownership decision was open-coded at each site. The runtime owns
that now. The compiler still decides shape and type; the runtime decides
whether a size is representable, whether a pointer may be released, and what
the status is.

| Symbol | Signature |
|---|---|
| `_ffc_alloc` | `void *_ffc_alloc(long long count, long long elem_size)` |
| `_ffc_calloc` | `void *_ffc_calloc(long long count, long long elem_size)` |
| `_ffc_realloc` | `void *_ffc_realloc(void *old, long long count, long long elem_size)` |
| `_ffc_dealloc` | `int _ffc_dealloc(void *p, int owns)` |
| `_ffc_alloc_status` | `int _ffc_alloc_status(void)` |

Sizes arrive as a separate element count and element size, never as a
product, so the multiplication that can overflow happens in the runtime, once,
where it is checked.

A count of zero is a valid request: Fortran allows a zero-sized array, and the
result is a non-null pointer released exactly like any other. Releasing a null
pointer succeeds, matching `deallocate` of an unallocated variable.

`owns` is the descriptor's `ARRAY_FLAG_OWNS_DATA` bit. A borrowed descriptor —
a section view or a dummy argument — never frees, and the runtime reports
`6005` rather than doing nothing silently. See the ownership and view-lifetime
rules in `ARRAY_DESCRIPTOR_ABI.md`, which this enforces at run time.

The runtime tracks the allocations it hands out, so releasing a pointer twice
is reported instead of corrupting the heap. That is also why emitted code must
not mix allocators: storage from a direct `malloc` is unknown to the runtime,
and releasing it would be reported as a double free.
`test_session_runtime_allocation_helpers_compiler` fails if any
compiler-emitted function still calls `malloc` or `free`.

| Code | Condition |
|---|---|
| 0 | success |
| 6001 | negative count or element size |
| 6002 | `count * elem_size` is not representable |
| 6003 | the allocator refused |
| 6004 | release of a pointer that is not live |
| 6005 | release of storage the descriptor does not own |

### Integer exponentiation

| Symbol | Signature |
|---|---|
| `_ffc_ipow_i32` | `int _ffc_ipow_i32(int base, int e)` |
| `_ffc_ipow_i64` | `long long _ffc_ipow_i64(long long base, long long e)` |

A default-integer `x**n` whose exponent is not a nonnegative literal and
every integer(8) `x**n` call these entries. A negative exponent gives
`1/(x**|n|)` in integer division, and products wrap modulo $2^{32}$ or
$2^{64}$.

### Bit model intrinsics

| Symbol | Signature |
|---|---|
| `_ffc_bits` | `long long _ffc_bits(int op, long long i, long long n, int bits)` |

POPCNT, POPPAR, LEADZ, TRAILZ, SHIFTL, SHIFTR, SHIFTA, MASKL and MASKR are
`op` 0 to 8. `i` holds the argument of a `bits`-bit integer sign-extended,
`n` is the shift count, and the result is sign-extended from `bits` bits.

### IEEE_ARITHMETIC inquiries

| Symbol | Signature |
|---|---|
| `_ffc_ieee_test` | `int _ffc_ieee_test(int op, double x, double y, int kind)` |

IEEE_IS_FINITE, IEEE_IS_NEGATIVE, IEEE_IS_NORMAL, IEEE_SIGNBIT and
IEEE_UNORDERED are `op` 0 to 4. A real(4) `x` arrives widened and is classified
as a float, which `kind` 4 selects. `y` is the second argument of
IEEE_UNORDERED.

### DATE_AND_TIME

| Symbol | Signature |
|---|---|
| `_ffc_dat_snapshot` | `void _ffc_dat_snapshot(void)` |
| `_ffc_dat_text` | `void _ffc_dat_text(int which, char *dest, long long len)` |
| `_ffc_dat_values` | `void _ffc_dat_values(int *values)` |

A DATE_AND_TIME call first takes one clock snapshot, then fills DATE
(`which` 0), TIME (1) and ZONE (2), blank-padded or truncated to `len`, and the
eight VALUES elements from that snapshot.

### Real model and Bessel intrinsics

| Symbol | Signature |
|---|---|
| `_ffc_real8` | `double _ffc_real8(int op, double x, double y)` |
| `_ffc_real4` | `float _ffc_real4(int op, float x, float y)` |
| `_ffc_exponent` | `int _ffc_exponent(double x)` |

FRACTION, SPACING, RRSPACING, NEAREST, SCALE, SET_EXPONENT, DIM, BESSEL_J0,
BESSEL_J1, BESSEL_Y0, BESSEL_Y1, BESSEL_JN and BESSEL_YN are `op` 0 to 12.
`x` is the real argument and `y` the second argument converted to the real
kind, the order N for BESSEL_JN and BESSEL_YN. EXPONENT takes either real kind
widened to double.

## Store width and the declared store type

A store takes its width from the **value** operand, with exactly one narrowing
exception: when the value is `i1` and the **instruction declares** a wider
type, the declared slot width wins. This pairing spans two repositories and
must not be broken from either side:

- `ffc` store entry points declare their slot explicitly by passing
  `slot_type` to `emit_store_typed`: `emit_store_i32` (`i32`),
  `emit_store_i64` (`i64`), `emit_store_ptr` (pointer), `emit_i8_store`
  (`i8`), and `emit_i16_store` (`i16`). A caller that omits `slot_type` gets
  the historical untyped behaviour (`typ = c_null_ptr`, width inferred from
  the value) byte-for-byte.
- `liric` `LR_OP_STORE` widens **only an `i1` value** into a wider declared
  slot. The restriction is deliberate: every `i1` value is canonicalised
  0/1 across the full register before it reaches a store (`LR_OP_ICMP` ends
  in `movzx`; narrow loads are `movzx`; narrow stores are byte-granular), so
  widening writes defined bits, never register garbage. Widening some other
  narrow value (for example an `i8` into an `i32` slot) could overwrite bytes
  a caller deliberately left alone - the same silent-corruption class this
  rule fixes - so it keeps the inferred width exactly.

The case that forced this is a `LOGICAL` element, which occupies a four-byte
slot: a comparison arrives as `i1`, so inference alone produced a
**one-byte store into a four-byte slot**, leaving the upper three bytes
uninitialised against a four-byte load. A `.false.` element then read back
whatever stack bytes were there, was nonzero, and printed `.true.` -
nondeterministically, from a byte-identical binary. Storing the declared slot
width writes a defined zero.

Any caller that writes a value into a slot wider than the value **should**
declare the destination width; for `i1` values it is required for
correctness. `test/test_logical_array_parity.sh` pins this behaviour and is
CI-blocking; it runs each shape at least twenty times (a `RUNS` floor of 20
is enforced inside the script) against gfortran, records each binary's md5,
and treats a nonzero binary exit as a failure so a correct-then-crash run
cannot pass. A single run of the broken compiler matched roughly two times
in three.

## Building the runtime


`runtime/ffc_runtime.c` is compiled by whichever C driver links an emitted
executable, and by clang in `runtime/CMakeLists.txt`. It states its own
language level and feature set — `#define _XOPEN_SOURCE 700` before any
include — instead of inheriting the invoking driver's defaults, because
`random`/`srandom` are POSIX rather than ISO C and a strict driver would
otherwise reach them only through an implicit declaration: a warning on a
lenient toolchain, a hard error elsewhere.

It is C, and only C flags apply to it. It lives in `runtime/`, never under
`src/`, where fpm would compile it with the Fortran flag set (`-J`,
`-ffree-form`, `-fimplicit-none`). `runtime/CMakeLists.txt` spells its clang
flags out rather than inheriting them. `test_runtime_link_compiler` enforces
both: it fails if any C source appears under `src/`, and it fails unless the
runtime builds under `cc -std=c11 -Wall -Wextra -Werror -pedantic`.

### Dependencies

`clang` and `liric_runtime_archive` are both required. Either one missing fails
configuration with a named `ffc runtime dependency missing: <name>` diagnostic;
neither is silently skipped. The archive tool is located through
`-DLIRIC_BUILD_DIR=`, the `LIRIC_BUILD_DIR` environment variable, or a sibling
LIRIC checkout.

## Unsupported ABI Work

- #53: array descriptors, allocatables, and pointer representation.
- Broader external-procedure signatures and descriptor-bearing `.fmod`
  procedure entries.
- #55: runtime I/O beyond the current scalar `printf` shim.

## Shared library boundary (`[extra.fo] link = "shared"`)

When `pic = "true"` and `link = "shared"`, `fo` folds the library objects once
into `build/fo/lib/lib_<hash>.so` and links every test executable against it,
instead of relinking a ~30 MB static archive into each of ~500 binaries.
Measured on this tree: per-test binary 15.6 MB -> 2.1 MB, `build/`
8.67 GB -> 1.27 GB, single-test link 0.109 s, cold `fo build` unchanged at
~33 s (`/var/tmp/ffc-goal/perf/w0_shared_lib.env`). Executables locate the
library through `DT_RUNPATH` written at link time, so no exported
`LD_LIBRARY_PATH` is required.

What the ABI guarantees does **not** change, and what now needs stating:

- The scalar class descriptor, its 32-byte layout and the slot order rule
  are unchanged. A test executable and the library are now two link units
  rather than one merged unit.
- A type must not be defined on both sides of that boundary and expected to
  compare equal by identity.
- Non-PIC objects cannot enter the shared object at all; the linker refuses
  them with `relocation R_X86_64_PC32 against symbol ... can not be used when
  making a shared object`. That is why `pic` is a precondition of `link`
  rather than an independent style option, and why the refusal is the correct
  diagnostic to surface.

Oracle: the full suite under the shared link reports the identical fail-name
set as the static baseline — `total=500 pass=489 fail=11`, zero new names
against `/var/tmp/ffc-goal/e339_base_failnames.txt`
(`/var/tmp/ffc-goal/perf/suite-w33.txt`) — and the rejection gate is
unchanged at 705 accepted / 213 rejected with `rc=0`
(`/var/tmp/ffc-goal/perf/gate-shared2.counts`).
