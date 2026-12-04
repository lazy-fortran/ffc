# ffc Support Contract

This document is the public contract for the active `ffc` compiler path.
A program is supported only when every construct it uses appears in
"Supported now". Everything else is unsupported until the linked issue is
closed with executable tests.

The legacy conversion spellings `float()` and `dfloat()` are supported for
scalar integer arguments of kinds 1, 2, 4, and 8. They return default
`real(4)` and `real(8)`, respectively, and require exactly one argument;
contained procedures with the same name retain normal procedure shadowing.

Contained real procedures shadow intrinsics in scalar expressions. Their
declared result kinds control arithmetic and conversion, and each call's side
effects execute once. Generic resolution still selects the matching specific,
including a generic that shares a name with one of its specifics. The gfortran
oracle is `test_session_contained_call_operand_compiler`.

## Frontend validation contract

FortFront rejects duplicate entity declarations in one lexical scope, local
variables that repeat a use-associated derived-type name, and DO/COMMON objects
that resolve to a type. It also rejects named-constant assignment targets and DO
variables, invalid LEN/LEN_TRIM argument counts, and mismatched closing program
or DO construct names. Legal BLOCK and dummy-argument shadowing and renamed
imports retain their normal bindings. The strict gfortran acceptance/output
oracle is `tools/test_name_namespace_collision_parity.py`; every pinned invalid
program must be refused.

## Fortran 2023 audit

The [F2023 delta inventory](F2023_DELTA.md) maps the additions in the
J3/24-007 Introduction to constrained support, atomic implementation issues,
or required coarray/image implementation gaps under [PLAN.md](../PLAN.md). It corrects the former Annex B.1
source pointer and enumerates the resulting
[FortFront issues](F2023_DELTA.md#atomic-issue-index) and
[ffc issues](F2023_DELTA.md#atomic-issue-index).

The audit records scope and implementation gaps. Its unsupported rows remain
unsupported until their producer metadata and native behavior pass independent
oracles. The inventory does not establish F2023 compliance. Proposed Synthesis
features stay outside the present denominator until their standard contract
is accepted.

## Architecture boundary

- FortFront owns lexing, parsing, AST storage, semantic analysis, type
  inference, diagnostics, and the compiler-facing frontend query APIs.
- `ffc` owns lowering from FortFront semantic data to LIRIC, the runtime
  ABI, diagnostics produced during lowering, object emission, executable
  emission, and behavioural tests for every claimed feature.
- LIRIC owns native code generation behind its session C API.
- New `ffc` compiler work uses LIRIC session C APIs through
  `iso_c_binding`.
- New `ffc` compiler work does not use LLVM bindings, MLIR bindings,
  HLFIR, or text-IR compiler paths.

## Architecture migration gates

The supported subset is being consolidated behind four contracts. New work
must use these contracts even when an older path still exists temporarily:

1. one FortFront binding identity across host, `ASSOCIATE`, `USE`, module, and
   submodule scopes;
2. one canonical descriptor for array storage, sections, dummies, pointers,
   allocatables, character arrays, and polymorphic views;
3. authoritative versioned `.fmod` records for imported callable and layout
   identity; and
4. one typed lowering engine for dispatch, array expressions, assignment,
   control flow, and I/O.

An implementation that reaches a construct through a text-name fallback,
legacy descriptor, guessed module layout, or parallel case handler is not a
new supported path. Such fallbacks must be removed with a behavioral oracle
when the corresponding migration issue closes. ABI or language-contract
changes also require matching updates to `RUNTIME_ABI.md`,
`ARRAY_DESCRIPTOR_ABI.md`, and the standard/FortFront contract that defines
the input semantics.

## Intrinsic allocatable owner contract

The direct LIRIC session supports standalone intrinsic integer, real (kind 4
and kind 8), and logical allocatable owners of rank one through rank three in
local and allocatable-dummy declarations. Runtime `allocate`/`deallocate`,
`allocated`, `size(a)` and `size(a, dim)`, column-major element read/write,
and dummy calls preserve the canonical descriptor and its three dimensions.
Whole-owner assignment between separate runtime-shaped owners of the same
supported kind reallocates the target and copies all elements. Scalar
broadcast remains limited to the existing descriptor cases where the static
extent is known. Rank four, derived allocatable components, aliases,
unsupported kinds, pointer/target owners, and unsupported whole-component
forms are explicit refusals.

## Intrinsic allocatable component contract

The direct LIRIC session supports rank-one and bounded rank-two allocatable
components of intrinsic integer, real, and logical type. Their component-owned
descriptors carry the data pointer and runtime extents; allocation,
`allocated`, `size` (with an optional dimension), column-major element
read/write, and deallocation are covered by the independent gfortran oracle.
Whole-component assignment, passing a rank-two component as an actual,
aliases, unsupported kinds, and rank greater than two are explicit refusals,
not partial support claims.

## Issue-422 polymorphic allocatable-array slice

A rank-1 `class(base_t), allocatable :: a(:)` array may be allocated with a
compatible concrete derived type-spec (`allocate(child_t :: a(n))`). The
allocation records the concrete dynamic type and its complete element stride,
so `select type (a)` can access both inherited and extension components of
each element. Incompatible type-specs and `SOURCE=`/`MOLD=` allocation of a
differing dynamic array type remain unsupported.

## Loop evaluation contract

For supported scalar loop state, `CYCLE` retains updates made on each branch
of a counted `DO`, `DO WHILE`, or bare `DO` before advancing the loop. Nested
loops preserve their separate branch state. Named `EXIT` and `CYCLE` resolve
any enclosing counted `DO`, `DO WHILE`, or bare `DO`, with case-insensitive
construct names; updates captured on the branch reach that target's exit or
latch. The independent gfortran oracles are
`test_session_cycle_branch_values_compiler`,
`test_session_construct_name_branches_compiler`, and
`tools/test_construct_name_exit_cycle_parity.py` (#455). The parity oracle
retains two known frontend refusals for a named loop beneath two unnamed loops
(#760). Scalar `integer(8)` loop state and branch merges retain their
native width, including reference dummies and EXIT/CYCLE paths. The wide-value
oracle is `test_session_integer8_loop_accumulation_compiler`. This does not
extend the supported kind of the counted-DO induction variable.

For fixed-size intrinsic array-element assignments, the direct session lowerer
copies the target's canonical element storage to stack memory before entering
the index loop. Every RHS and mask read resolves against that snapshot, while
the assignment address remains the original target. A block body is emitted as
one complete index nest per statement, so later statements observe all stores
from earlier statements. Reverse and ascending alias cases, plus a two-
statement ordering case, are covered by
test_session_forall_alias_compiler. Allocatable, runtime-shaped, character,
derived, and nonconforming-shape FORALL targets remain rejected or pending
their descriptor-specific contracts.

## Integer-specified character result widths

An explicit `character(len=k)` function result captures the scalar integer
specification variable before body assignments. Its descriptor retains that
width for padding, truncation, and initial substring writes, even if the dummy
changes later. Negative lengths become zero before integer-kind conversion;
lengths above `2147483647` produce a runtime diagnostic before allocation.
The gfortran oracle is `test_session_integer_character_width_compiler`.
`character(n)` function prefixes use the same declaration path, resolving
dummy and host bindings before capturing the width. Positive named constants
are supported through `2147483647`; larger constants diagnose before narrowing.
Zero and negative named constants retain an explicit refusal. The differential
and ownership oracle is `test_session_character_prefix_compiler`.
General length expressions and automatic local declarations remain under #348.

## File inquiry expressions

`INQUIRE(FILE=...)` evaluates a character expression once and queries a trimmed,
terminated copy without changing the Fortran value. The copy is released after
the query. Variables, concatenation, and filenames containing commas are covered
by `test_session_inquire_file_expression_compiler` against gfortran.

## Binding and module-boundary contract

Default-integer contained and module function results convert to the enclosing
real expression's kind. Generic selection uses argument kinds and ranks before
classifying the result, and array bindings retain precedence over host procedure
names. The behavioral oracle is `test_session_integer_call_real_operand_compiler`.

Host association, `ASSOCIATE`, `USE`, module, and submodule references are
resolved by FortFront binding identity. The lowering context may retain a
Fortran spelling for diagnostics, but it must not synthesize storage or an
imported declaration from that spelling when the binding edge is absent. A
public module procedure whose call ABI is not yet supported is still recorded
in the versioned `.fmod` export set as non-callable metadata, so a separate
consumer can validate `use, only:` against the defining module. Attempting to
call that non-callable export remains a diagnostic; it must not silently bind
to a different procedure or be reported as an unknown module name. The
derived-dummy subroutine and function regressions in
`test_session_read_fmod_compiler` cover this boundary, with gfortran accepting
the function consumer as the independent positive oracle. Imported derived
types and host-polymorphic selectors remain unsupported until their public
FortFront binding facts and matching ffc behavioral tests land (see #584 and
FortFront #2974). FortFront's nested `ASSOCIATE` owner binding is corrected at
`d1c6a894`, with the direct-session regression covered by
`test_session_associate_selectors_compiler`.

## DATA zero-fill and object-count scaling

A `DATA` statement gives initial values; every element it does not reach stays
initialized to zero (F2018 8.5.16). Lowering records the symbol index of each
distinct DATA array so the whole-array zero-fill is emitted once per array and a
second `DATA` on the same array never erases the first.

That record grows on demand and imposes **no limit on the number of DATA
objects**, because the standard states none. A fixed 64-entry list previously
refused valid programs at the 65th distinct array (`DATA zero-fill seen list
overflow`) while gfortran accepted them; reintroducing any fixed ceiling,
at any size, reproduces that defect. Acceptance therefore scales without a
boundary, and the genuine DATA refusals stay: a named constant, a `POINTER`
object, or a symbol already initialized in its declaration are still rejected,
each with a line and column rather than a bare `file:1:1`.

`test/test_data_zero_fill_seen_growth.sh` pins 64 (last size the old fixed list
handled), 65 (the false reject), 130 and 300 against gfortran byte-exactly, and
asserts a zero-filled element is actually observed in the output, so acceptance
with the memset skipped cannot pass.

## USE ONLY operator generic specs (#2887)

A `USE m, only: operator(X)` item names a generic spec, and the six relational
operators each have two spellings that denote one spec (F2018 19.3.2.3): `==`
and `.eq.`, `/=` and `.ne.`, `<` and `.lt.`, `<=` and `.le.`, `>` and `.gt.`,
`>=` and `.ge.`. Export validation therefore compares canonical classes, not
literal tokens: a module declaring `interface operator(.ne.)` exports the spec
that `only: operator(/=)` imports, and the reverse.

Equivalence does not cross classes. `.lt.` does not export `<=`, `.gt.` does
not export `>=`, and an operator the module never declares is still a hard
rejection. A user-defined relational operator over default integers conflicts
with the intrinsic, so the fixtures use a derived-type operand.

BIND(C) name checking is unchanged and remains strict: a module subroutine whose
`bind(c, name=...)` differs from its interface body's label is rejected, naming
both labels, matching gfortran on `pr89943_3` (`runFu`/`runFoo`). That cluster
was reported as a false reject and is not one; the negative fixture is pinned in
`test/test_use_only_operator_spelling.sh` so a later relaxation cannot pass
silently.

### Known limit: validation only, not dispatch

The equivalence above covers the import door - validating `only:` items. It does
not reach the overload table. `src/session_program_lowering_interface.inc` keys
operator generics on the literal declaration token, so an expression written in a
spelling the module did not declare still fails to resolve (declaration `.eq.`
with `a == b` in the body, declaration `/=` with `a .ne. b`, and the other ten
cross-spellings gfortran accepts). It fails as an unresolved identifier, not as a
wrong value - 0 miscompilations across 24 measured runs, and matching spellings
dispatch correctly. Importing the alternate spelling therefore succeeds while
*using* it does not, and that asymmetry is the present boundary of this contract.
Closing it means canonicalising the overload-table key there, plus the
private-symbol compare in `session_program_lowering_derived_module_ops.inc`,
which still compares the raw `operator(<spelling>)` string.

## Supported now

### Unlimited-polymorphic assumed-shape arrays

`class(*), intent(in) :: values(:)` accepts whole, nonallocatable,
nonpointer, nontarget explicit-shape arrays of default `integer`, default
`real`, or `real(8)`. Ranks 1 through 4 use the canonical array descriptor;
`select type (items => values)` retains its borrowed shape and column-major
strides. Its reserved word carries distinct intrinsic ids, including separate
ids for default real and `real(8)`. Logical and other kinds, sections,
allocatable ownership, pointer/target ownership, and global storage remain
named refusals. The independent gfortran differential oracles are
`test_session_class_star_assumed_shape_compiler` and
`test_session_class_star_rank2_assumed_shape_compiler`.

### Runtime-descriptor rank-2 allocatable copy

Direct LIRIC/session lowering supports `a = b` between separate local rank-2
intrinsic allocatables of default `integer`, `real`, or `logical` kind when
the source shape is available only in its runtime descriptor. The target is
reallocated to both source extents and copied with a bounded column-major
loop. The focused differential oracle checks allocation state, both extents,
values across two shape changes, and non-aliasing after source mutation.
Rank-1 runtime-descriptor copy behavior is preserved. Components, aliases,
global mutable state, unsupported kinds, and ranks above two remain cleanly
unsupported and retain their existing diagnostics.

| Area | Supported contract |
| --- | --- |
| Runtime automatic arrays | A local automatic `integer`, `real(4)`, `real(8)`, or `logical` array with runtime bounds supports ranks 1 through 4 for descriptor-backed element read/write and whole-array scalar broadcast. Rank-1 and rank-2 retain scalar `sum` over integer or real elements; rank-1 additionally retains `size`, integer `sum`, `lbound`/`ubound`, whole-array `print`, copy, and constructor operations documented below. Runtime bounds checks are not emitted. |
| Input | Standard Fortran source parsed by FortFront's compiler-facing API. Lazy Fortran and Infer-mode inputs are accepted only when FortFront produces the same supported semantic constructs. A `.lf` file, or any file compiled with `--infer`, is Lazy Fortran. In lazy mode, variables without explicit declarations are resolved from FortFront's `inferred_type`: `integer`/`real`/`logical` and array-element kinds are seeded as symbols so assignment targets, DO indices, READ targets, and array identifiers lower without a "was not declared" error. Explicit declarations remain authoritative: an inferred seed never overwrites a name found in a `declaration_node` or a USE-imported module variable. Lazy mode also applies the Lazy Fortran dialect defaults (#438): a kind-less `real` is `real(8)`, and a dummy argument declared without an explicit `INTENT` is `INTENT(IN)`, so redefining it is a compile-time error. Both defaults are driven by the input mode recorded in the lowering context; a standard Fortran source keeps the processor default real kind and the language rule that only an explicit `INTENT(IN)` protects a dummy. |
| Output | Native executable or object file emitted by LIRIC. |
| Program unit | One main program plus contained procedures, or a file of one or more top-level modules with no main program. A program-less module file lowers to a no-op main: it compiles to an object with `-c` (each module's procedures under their mangled symbols) and links to an empty executable, matching gfortran's own module-only object. When one or more modules precede the program in a single file, FortFront wraps both under a multi-unit container; the program's own contained procedures are registered and lowered from inside that container. A program-contained scalar function therefore resolves as contained both as a whole right-hand side and as an arithmetic or intrinsic-call operand, and its side effects execute exactly once. |
| Scalars | Scalar `integer`, `real`, and `logical` declarations and assignments. Compound declarations (`integer :: a, b, c`). Non-default integer kinds `integer(1)`/`(2)`/`(8)` (also named via `int8`/`int16`/`int64` and the `iso_c_binding` C-interop kind names, including `c_size_t`/`c_intptr_t`/`c_ptrdiff_t`/`c_intmax_t` and the `c_int_least*`/`c_int_fast*` family) support declaration, assignment, `+`/`-`/`*`/`/` arithmetic, comparison, and `print`. `real(8)` accepts the conventional double-precision kind alias names `dp` and `wp` in addition to `real64`/`c_double`/`8`. `complex`/`complex(8)` scalars support declaration, `+`/`-`/`*`/`/` arithmetic (including a mixed real/complex operand, which promotes the real side with a zero imaginary part), `cmplx()`, `real()`/`aimag()` component extraction, `conjg()`, `abs()` (the real magnitude via libm `hypot`), and `print`. The `%re`/`%im` complex-part designators read and write a scalar complex or a fixed-size complex array element (`x%re = 1`, `x(i)%im = 4`, and reads such as `x%re`/`x(i)%im`); `real()`/`aimag()` likewise accept a complex array element (`real(x(i))`, `aimag(x(i))`). `cmplx()` accepts a single value argument (imaginary part zero) and a trailing kind selector, whether keyword (`cmplx(x, y, kind=8)`) or positional (`cmplx(x, y, 8)`); the result kind follows the assignment target, so the selector is ignored. `dcmplx()`/`dconjg()` behave like the double-precision `cmplx()`/`conjg()`, and `real(z, kind)` extracts the real part with a trailing kind selector. A `cmplx()`/`dcmplx()` component argument may be an integer or a mismatched-precision real subexpression; it is widened (integer or single) or narrowed (double) to the target component precision. An integer or real scalar assigned directly to a complex variable becomes the real part with a zero imaginary part, and a complex-to-complex assignment across kinds (`complex(4) = complex(8)` and the reverse) converts both components. A single complex argument to `cmplx()`/`dcmplx()` (`cmplx(z, kind=8)`) is a kind conversion that carries both components. The double-precision kind aliases `dp` and `wp` resolve on `complex(dp)`/`complex(wp)` declarations, matching `real(dp)`. Scalar `parameter` named constants for `integer`, `real` (incl. `real(8)`/`real(dp)`), `logical`, and assumed-length `character(len=*)` with a compile-time literal initializer; the constant folds into uses in expressions, conditions, and `print`. Array, derived-type, and non-literal-expression parameters stay unsupported. The F2008 `TYPE(intrinsic-type-spec)` spelling (`type(integer)`, `type(real)`, `type(real(kind=4))`, `type(logical)`, `type(character(len=N))`, `type(complex)`, `type(double precision)`) names the intrinsic type itself and lowers exactly like the corresponding bare intrinsic declaration. A real literal's kind suffix naming another declared `integer, parameter` kind constant (`1.0_rk` where `integer, parameter :: rk = 8`) resolves that parameter's folded compile-time value instead of relying on a fixed alias list. Declaration-side `real(prec)`/`integer(prec)`/`complex(prec)` kind specs resolve the same way: any declared `integer, parameter` kind name (not just `dp`/`wp`) folds to its compile-time value and maps to the matching storage kind, on scalar declarations, `parameter` constants, derived-type components, dummy arguments, function results, and module variables. The old-style `parameter (name = expr)` statement declares a named constant: with no type declaration for the name it takes its implicit type (`I`-`N` integer, otherwise default real) and folds into later specification expressions such as array bounds. |
| Enums | Program-scope `enum, bind(c) ... end enum` blocks. Each `enumerator` binds an integer named constant of default kind: value is the explicit initializer (signed decimal literal), else the previous enumerator plus one, starting at zero. Multiple names per `enumerator` line and several enum blocks per program are supported; the constants fold into expressions, `print`, and `select case`. Module-scope enums and non-literal initializers stay unsupported. |
| Characters | Fixed-length allocatable scalar assignment from a whole character variable or substring preserves the declared width, padding or truncating the copied value; deferred-length destinations adopt the source length. Scalar nonallocatable fixed-length and assumed-length character dummies support intrinsic assignment through a whole scalar actual: the dummy pads or truncates at its own length, leaves the actual's remaining bytes intact, and snapshots an overlapping source before writing. An assumed-length dummy preserves a deferred allocatable actual's length and allocation; optional fixed-length dummies keep their declared width while absent arguments remain safe behind `present`. Character literal substrings accept constant, runtime and arithmetic-expression bounds, including omitted bounds, and work as `len` arguments and concatenation operands. Runtime bounds that define an empty substring produce length zero. Character literals, fixed-length `character(len=N)` variables, deferred-length `character(len=:), allocatable` with assignment, concatenation including self-aliasing and three-way concat, and compile-time `//` folding for character literal chains. A fixed-length target may also be assigned another character variable or a `trim`/`adjustl`/`adjustr`/`achar`/`char`/`repeat` result; the source is copied and blank-padded or truncated to the target's declared width, matching gfortran's fixed-length assignment. `==`, `/=`, `<`, `<=`, `>`, `>=` between character operands (variables, literals, `trim`/`adjustl`/`adjustr`/`achar`/`char`/`repeat` results, and `//` chains) use Fortran's blank-padded lexical ordering. `SELECT CASE` on a character selector accepts a lexical range label (`case ('a':'j')`) alongside literal labels. A character `parameter` named constant may declare a fixed length (`character(len=N), parameter`), which pads or truncates the folded initializer to N; its initializer may concatenate an earlier character named constant (`z = x // y`), not just literals. A local declared `character(len=len(other))`, where `other` is an already-declared character variable (a fixed-length or assumed-length dummy, for instance), takes its length from `other`'s runtime length at the point of declaration; assignment and further use behave like an ordinary local of that length. A runtime length expression `len(name)` or `len(name)+k` / `len(name)-k` (integer literal offset), and a bare declared integer variable, set the declared width once from the runtime value at the point of declaration; the object is then an ordinary fixed-width character of that runtime width: assignments blank-pad or truncate to it, a negative width reads as zero, and function results carry the same computed width back to the caller through the character descriptor. Length expressions calling a user function, or an intrinsic other than `len`, stay unsupported. The positional length form `character(N)` (including `character(*)` and `character(:)`, and the `character(N) function f()` prefix) is accepted as a spelling of `character(len=N)`. |
| Expressions | Integer and real literals, scalar variable references, integer and real arithmetic, integer comparisons (default `integer` and non-default `integer(1)`/`(2)`/`(8)`), scalar logical conditions. |
| Termination | Falling off `program main` returns zero. `stop <integer expression>` returns the integer expression as process status. |
| `if` | Integer comparison `if` blocks with terminating branches or branches that assign mergeable scalar values; scalar logical `if (flag)` conditions, including `.not.`/`.and.`/`.or.`/`.eqv.`/`.neqv.` trees, a logical array element (`if (flags(i))`), a derived-type logical component (`if (x%flag)`), `allocated(a)` on an allocatable array or deferred-length character, and a contained logical function's result. The one-line `if (cond) stmt` form without `then` works with any of these conditions. An `if` construct (block or one-line) whose then body is empty lowers as a condition-only branch: the condition is still evaluated and the branch merges with no body statements. A character relational comparison (`==`, `/=`, `<`, `<=`, `>`, `>=`, including the dotted `.eq.`/`.ne.`/etc. spellings) uses Fortran blank-padded lexical ordering; either operand may be a character variable, literal, `//` concatenation, `trim()`/`adjustl()`/`adjustr()`/`repeat()`/`achar()`/`char()` result, a character array element (`arr(i)`), or a character-returning contained function call (`label(i) == "one"`). Array-element writes inside `if` branches are recognised even when the FortFront semantic flag is missing. A relational comparison (`==`, `/=`, `<`, `<=`, `>`, `>=`) whose two operands are of clearly incompatible intrinsic type classes (numeric versus character, or logical versus either) is rejected with a "mismatched types" diagnostic when both operand types are statically obvious (a literal or a declared scalar); an operand whose type is not statically resolvable leaves the comparison to the normal lowering path. |
| `do` | Counted `do` loops with integer bounds and literal integer step (positive or negative), including nested loops in a contained procedure. Statements after a nested loop nest remain in source order and execute after the nest; `test_session_nested_do_tail_compiler` compares the emitted output byte-for-byte with a gfortran oracle. This contract requires FortFront `f3ab76ba` or newer, whose generic construct-span scanner handles the two-word `end do` terminator without absorbing following statements. |
| `goto` / labels | Simple `goto <label>` to a statement label in the same main program, including the arithmetic `if (e) l1, l2, l3` form that FortFront desugars to labelled `goto`s. A body that carries any statement label is lowered label-aware: each labelled statement starts a basic block, a `goto` branches to it, and every scalar integer/logical local is held in a stack slot so its value survives arbitrary branch edges (the backend rebuilds SSA). Computed `goto (l1, l2), e` selects the 1-based label named by `e`; a selector outside the label-list bounds falls through to the next statement. Branches across a contained procedure boundary remain outside this contract. |
| `pause` | `pause` and `pause <message>` write the gfortran-compatible banner and resume prompt to stderr, then wait for stdin. End-of-file terminates with status zero after flushing earlier output; statements after the `pause` do not run. |
| `select case` | Single-arm or multi-arm `SELECT CASE` with literal integer labels, integer or character ranges (`case (1:5)`, `case ('a':'j')`), character labels, multi-label arms (`case (1, 5)`), and `case default`. Arms may terminate (`stop`/`return`) or fall through to a merge after the construct; non-terminated arms carry mergeable scalar values via an N-way PHI. An integer `SELECT CASE` whose CASE labels overlap is rejected with a diagnostic when the overlapping bounds are integer literals (single values, closed ranges, and open-ended ranges are compared; non-constant labels are skipped). |
| `select rank` | Static-rank selectors retain the existing inline dispatch: the matching `rank (n)` arm is lowered, otherwise `rank default`. A genuine assumed-rank slice is supported for one contained subroutine with one scalar-element `REAL` dummy declared `x(..)`: the caller passes the canonical 200-byte `array_descriptor_t`, the runtime rank is read from the descriptor, and the matching `rank (n)` arm executes with its base pointer and runtime extents bound (rank-1 uses its descriptor byte stride; rank-2, rank-3, and rank-4 use column-major element addressing from the descriptor extents). Multiple `rank (n)` arms dispatch at run time, `rank default` runs when no arm matches, a construct whose rank matches no arm and that has no `rank default` terminates normally without executing an arm (F2018 11.1.2.6), and a construct with no arms and no `rank default` lowers to a no-op. `rank (*)` is refused with a named diagnostic, as are scalar actuals, `rank (5)` and above (only ranks one through four are supported for the assumed-rank slice), sections/aliases (including pointers), non-REAL elements, ownership, and global-state cases. Whole-array reductions and other dynamic-shape operations remain outside this slice. |
| `where` | Single-statement `where (mask) a = expr` and the construct form with masked and unmasked `elsewhere` and nested `where`, over fixed-size rank-1 integer, `real` (kind 4), and `real(8)` arrays. The mask is a scalar comparison whose operands are conforming array elements or broadcast scalars (`a > 0`, `b == 0`); integer masks use `==`, `/=`, `<`, `<=`, `>`, `>=`, real masks use `<`, `<=`, `>`, `>=`. Each mask is evaluated once when its `where` or `elsewhere` statement is reached, combined with the enclosing control mask, and each body assignment selects per element between the body value and the current element. Body right-hand sides accept whole-array `+`, `-`, `*`, scalar broadcast, and the elemental real intrinsics that lower to libm (`sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `abs`). Array-section operands are rejected with a diagnostic. |
| `forall` | Single-statement `forall (i = lo:hi[:stride]) a(i) = expr` and the block form `forall (...) ... end forall`, over integer loop indices. Each index lowers to a counted loop; the indices form a sequential loop nest, so a multi-index `forall (i = ..., j = ...)` and a `forall` body that itself contains a `forall` both lower as nested loops. An optional trailing mask (`forall (i = lo:hi, i > 2) ...`) guards the body with a conditional branch; the mask is a scalar comparison over the loop indices and broadcast scalars. Body assignments write rank-1 or rank-2 array elements directly to memory. Masks whose operands are array elements (`a(i) > 0`) are rejected with a diagnostic. |
| `associate` | `associate (name => expr)` over scalar integer, real, or logical selectors, with one or several associations in one construct (`associate (u => a, v => b)`). Each name binds to the selector value for the construct body; the binding is dropped at `end associate`. The body may read the name in expressions, `print`, `stop`, and assignments. A rank-1 unit-stride array-section selector (`associate (x => a(lo:hi))`, source element kind integer, real(4), or real(8)) binds the name to a view onto the section's own storage, reindexed to lower bound 1: `size(x)`, element read, and element write all flow through to `a`. A scalar derived-type component selector (`associate (s => a%comp)`, component kind integer, real, or logical) binds the name to the component's own storage address: reads and writes through `s` flow to `a%comp`. Non-unit-stride and rank-2 array-section selectors, array-expression selectors (`z => x + y`), and character selectors are not yet supported. |
| Procedures | Contained integer, real, and logical functions and subroutines, including early `return` inside each. A function whose result type is left to Fortran implicit typing (no explicit result type on the header and no body declaration of the result variable) takes the default letter-rule kind: a result name beginning `i` through `n` is integer, otherwise real. An in-scope `implicit` statement that overrides the default is not honoured for the result kind. `stop` inside a contained procedure terminates the program via libc `exit`. Scalar procedure actual arguments use pointer parameters with copy-back for variable actuals. `optional` integer dummies are supported with `present(arg)`: an omitted actual is passed as a null pointer (the caller pads to the callee's parameter count) and `present` is a null check. `if (...)` without an `else` and `.not.` in a condition are supported. A `character(len=*), intent(in)` dummy receives a character actual (deferred-length variable or literal) through a {data pointer, length} descriptor, so `len`/`len_trim` see the actual length. A fixed-length `character(len=N), intent(in)` dummy uses the same descriptor but keeps its own declared width N rather than the caller's runtime length, so it sees exactly the first N bytes of a longer actual. A `character(len=:), allocatable, intent(out)` dummy receives the address of the actual variable's own descriptor, so an assignment inside the callee writes the new data and length back to the caller. A scalar actual (a scalar literal or an identifier bound to a non-array symbol) passed where the callee declares an array dummy is rejected with a `Rank mismatch in argument` diagnostic (F2018 15.5.2.4); the callee must be a procedure defined or interfaced in the same unit (an external call without an explicit interface is left alone); a nonallocatable actual with statically fewer available elements than an explicit-shape dummy (whole array, array element, array section, array constructor, or `reshape`) is rejected with `Actual argument contains too few elements`. A call passing more actual arguments than that same in-unit callee declares dummies is rejected with a `More actual than formal arguments` diagnostic; fewer actuals than dummies is left to the optional-padding path (a trailing omitted optional dummy stays valid), and a type-bound call carrying a hidden receiver is not count-checked. A contained procedure may reference a host-associated named constant (an `integer, parameter` of the containing program or module) in an integer expression; the value folds from the declaration FortFront's binding resolution names at the reference, so an identically spelled constant in a module the unit does not `use` stays invisible and keeps the undeclared-name diagnostic. Host-associated intrinsic scalar variables use binding-keyed global storage shared with the host; their declared type from the declaration registry is authoritative even when use-site inference inside an internal function reports a different implicit type. Reads and writes in the contained procedure are therefore visible in the host. Actual arguments may be written as keyword actuals (`call sub(b=2, a=1)`, `r = f(hi=3, lo=1)`): positional actuals fill the leading dummy slots and each keyword actual binds to the dummy its name selects, taken from the callee's definition or interface in this unit or from the dummy names a separately compiled module procedure records in its `.fmod`. A dummy no actual reaches is passed as an absent optional (null pointer). A keyword naming no dummy of the callee, a dummy supplied more than once (by two keywords or by a positional and a keyword), and a positional actual written after a keyword actual are each rejected with a diagnostic; a keyword call to a callee with no visible signature, and keyword actuals in a type-bound call, stay unsupported. |
| Intrinsics | **Numeric:** scalar `abs`, `iabs`, `min`, `max`, `mod`, `modulo`, `sign`, `dim` for integers; `abs`, `min`, `max` for reals; `real()` (integer-to-f32; a BOZ-literal-constant argument reinterprets its bit pattern as the result kind's representation, per F2008 13.7.128, instead of converting the magnitude), `dble()` (any-to-f64, same BOZ bit-reinterpretation), `int()` (truncate toward zero), `nint()` (round half away), `floor()`, `ceiling()` as integer results. These lower inline with LIRIC scalar ops and PHI merges. **Math:** real transcendentals `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `gamma` (`tgamma`), `log_gamma` (`lgamma`), and `hypot` lower to the matching libm call on `real(8)` operands; integer actuals promote to real first. `aint` (truncate toward zero) and `anint` (round half away from zero) lower to libm `trunc`/`round` for `real(4)` and `real(8)` arguments, elementally over a whole real array, and take an optional `KIND` selector: a foldable 4 or 8 fixes the result kind (the argument converts to that kind first, matching gfortran), an unfoldable selector keeps the wide `real(8)` result, and any other kind is rejected; a nonreal argument is rejected. **Numeric-model inquiry:** scalar `tiny(x)`, `huge(x)`, and `epsilon(x)` of a `real` argument (a literal, an array constructor, or a variable of kind 4 or 8) lower to the constant real value for the argument's kind and are usable in real expressions, conditions, and `print`; `huge` of an `integer` argument keeps folding to its integer bound. **Bit:** `iand`, `ior`, `ieor`, `not`, `ishft`, `ishftc`, `ibits`, `ibset`, `ibclr`, `btest`, `bit_size` on default `integer` values. **Bit reinterpret:** scalar `transfer(source, mold)` between `integer(4)`/`real(4)` and between `integer(8)`/`real(8)`, reinterpreting `source`'s bit pattern as `mold`'s type by storing through a typed stack slot and loading it back with the other type (the same memory-punning `EQUIVALENCE` already relies on); `source` may be an identifier, a declared or allocatable array element, or a literal, and same-kind `transfer` is the identity. A whole-array assignment `a = transfer(source, mold[, size])` applies the same reinterpretation elementwise: `source` is a scalar expression or a declared whole array, the source and result element kinds must share a byte size, `size` (when present) must be a non-negative compile-time constant equal to the result array's size, and the source must supply at least as many elements as the result. Rank-one runtime sources additionally follow the descriptor TRANSFER contract below. Other source/mold kind pairings (including character or narrower integer kinds), higher-rank runtime sources, and a non-constant `size` stay unsupported. **Array:** `size`, `sum`, `product`, `maxval`, `minval`, `norm2` (real arrays only, scalar over a whole array or a rank-1 section, and `norm2(a, dim)` over a rank-2 real array into a rank-1 real target; computed as a scaled sum of squares so mixed magnitudes do not overflow or underflow), `dot_product`, `matmul`, `reshape`, `transpose`, `lbound(a, dim)`, `ubound(a, dim)`, `shape` (array target), `count(mask)`, `any(mask)`, `all(mask)` yielding a scalar in any context (assignment RHS, `if` condition, `print`, sub-expression): the mask may be a bare whole logical array, a bare logical array section (`count(l(2:4))`, `any(l(1:2:2))`, `all(l(7:1:-2))` - stride and reverse sections included, reduced over the section extent in storage order), a logical array constructor (`all([.true., .false.])`), or an elementwise comparison whose operands are whole arrays, rank-1 array sections (`any(a(2:4) /= b(2:4))`), array constructors, or broadcast scalars, using a relational (`==`, `/=`, `<`, ...) or logical-equivalence (`.eqv.`, `.neqv.`) operator; a real whole-array operand may be wrapped in elemental `abs`, as in `any(abs(samples) > tolerance)`; `maxloc`/`minloc` on a rank-1 integer or real array, returning the scalar 1-based index of the first extreme element, with an optional `dim=1` and an optional logical-array `mask` (masked-out elements are skipped; index 0 when none qualify); `lbound`/`ubound` return the declared bound as a compile-time constant. `sum`, `product`, `maxval`, `minval`, and `count` accept `MASK=` (or the positional mask) over fixed-size rank-1 arrays (#766): the mask may be a declared logical array or an elementwise comparison; masked-out elements skip the accumulator update (a masked-out `product` element is skipped with identity 1, never multiplied as 0); `maxval`/`minval` track a found flag and answer gfortran's measured empty-selection values (`-HUGE`/`+HUGE`, which invert the F2018 prose - the reference here is the reference compiler). `DIM=` and `KIND=` on reductions, and `MASK=` over runtime-extent, allocatable, section, or expression sources, stay refused with diagnostics naming the unsupported piece; a silently dropped keyword was how #766 produced wrong sums with no signal. **Character:** `len`, `len_trim`, `trim`, `adjustl`, `adjustr`, `index`, `scan`, `verify`, `repeat`, `achar`, `char`, `iachar`. `index`, `scan`, and `verify` honour `BACK` (#764): with `.true.` the search reports the rightmost match (`verify`: the rightmost character outside the set), accepted positionally or as `BACK=`, as a literal or as a runtime scalar expression; the search continues past each match and overwrites the recorded position, so the last qualifying position survives. `KIND` is accepted only as a foldable constant `4` (results are default `INTEGER(4)`); any other kind and any unknown keyword are refused with a diagnostic naming it - a silently dropped keyword was how #764 produced wrong indices with no signal. A fixed-width character result or deferred target (`character(len=N)` prefix, `character(len=N), allocatable`) pads or truncates the value ON ASSIGNMENT to the declared width N (F2018 7.2.1.52), including when the source is another character variable of different length (#755). **Command line:** `command_argument_count()` and `get_command_argument(i, value)` in the main program (no optional `length`/`status`). **Iso_c_binding:** `c_loc(x)`, `c_associated(p)`, `c_f_pointer(p, fptr)` on `c_ptr` scalars; `c_f_strpointer(cstring, fstrptr, nchars)` associating a scalar `character(len=:), pointer` with borrowed C character storage, where `cstring` is a `c_ptr` expression and the associated length is the number of characters before the first C null byte capped at `nchars` (the C target is never freed; character-array `cstring` actuals and array `fstrptr` targets stay unsupported and `nchars` is required). **Kind inquiry:** `selected_int_kind(r)` and `selected_real_kind(p[, r])` are constant-folded to the gfortran kind number at lowering time; arguments must be compile-time integer expressions. **Compile-time integer folding:** in array-bound and integer-`parameter` initializer positions, `kind(x)` (of a literal or declared entity, including a numeric or named kind suffix such as `0_8` or `0_int64`), `size(arr[, dim])` of a fixed-size array, `len(s)` of a fixed-length character, `min`/`max` over two or more compile-time integer arguments, `int(x[, kind])` of an already-integer argument, `huge(x)`, `bit_size(x)`, `precision(x)`, `range(x)`, `digits(x)`, `radix(x)`, `minexponent(x)`, `maxexponent(x)`, and `selected_char_kind(name)` (`"default"`/`"ascii"` fold to 1, `"iso_10646"` to 4, anything else to -1) fold to their constant values, as does `selected_logical_kind(bits)` (4 when `bits <= 32`, else -1). `mod`, `modulo`, `sign`, `dim`, `abs`, `iand`, `ior`, `ieor`/`xor`, `not`, `ishft`, `ishftc`, `ibits`, `ibset`, and `ibclr` fold over compile-time integer arguments; a comparison (`==`/`/=`/`<`/`<=`/`>`/`>=`, symbolic or dotted) and `.and.`/`.or.` between two compile-time integer or `.true.`/`.false.` operands fold to 1/0, and `merge(tsource, fsource, mask)` selects on that folded mask. `product(arr)`, `sum(arr)`, `maxval(arr)`, `minval(arr)` (no `mask`/`dim`), and `dot_product(a, b)` fold over an array-constructor literal or a named integer `parameter` array; a `parameter` array itself may be declared with a literal array-constructor initializer and indexed by a compile-time constant (`arr(k)`) in these positions. An adjustable-array dummy bound folds from its call-site actual (a literal, a named constant, or a `size()`/intrinsic expression over the caller's array) even when the caller's actual and the callee's own dummy share the same name. A non-default-kind integer `parameter` (`integer(int64), parameter :: n = ...`) folds in those positions like a default integer parameter, including via a bit-intrinsic initializer the runtime scalar-initializer lowerer does not otherwise support. A bare `iso_c_binding` kind name used as a value (`integer, parameter :: lp = c_bool`) folds to the kind number gfortran reports for it (`c_bool`/`c_char`/`c_signed_char`/`c_int8_t` = 1, `c_short`/`c_int16_t` = 2, `c_int`/`c_int32_t`/`c_float` = 4, `c_long`/`c_long_long`/`c_int64_t`/`c_double`/`c_size_t`/`c_intptr_t` = 8). `selected_real_kind` only ever folds to a kind direct LIRIC session can actually store (4 or 8); it does not offer the extended/quad kinds (10, 16) gfortran may report, since a `real` declaration with such a kind silently narrows to f32 rather than being honored. |
| File I/O | `open(unit=u \| newunit=u, file=path[, status=...])` maps to `fopen`: `status='old'` opens for update (`r+`); `status='new'`/`'replace'` opens for update, truncating (`w+`); no `status=` (or `status='unknown'`) probes with `r+` first and falls back to `w+` only when the file does not already exist, matching gfortran's default `STATUS='UNKNOWN'` (an existing file's content is preserved, not truncated); a bare `open(u)` with no `file=` opens a scratch file (`tmpfile`). `close(u[, status='keep'|'delete', iostat=ios, iomsg=msg])` disconnects the unit, keeps a named file by default, deletes it for `status='delete'`, and reports invalid status values through nonzero `iostat`/`iomsg`; `rewind(u)` calls `rewind`. `write(u, *) items` and a literal-format `write(u, fmt) items` write list-directed/edit-descriptor output to the unit (see the `print` row's descriptor coverage) but not character items. A stream-opened unit also accepts list-directed syntax for scalar integer and logical unformatted transfer; the emitted bytes use the declared kind width. `read(u, *) items` and a numeric-edit-descriptor `read(u, fmt) items` read whitespace-delimited tokens via `fscanf`, for integer, real, logical, and fixed-length character scalar targets (a logical token converts like gfortran: `T`/`t`/`.T`/`.t` true, anything else false) (a character token reads up to the next blank, then blank-pads/truncates to the declared length); `iostat=` reports `iostat_end` (-1) at end-of-file from `feof`, `5010` when a field failed to convert (the destination keeps its previous value), and 0 otherwise, and `end=<label>` transfers control on end-of-file inside a labeled program body. A numeric unit used without `open` is implicitly preconnected to `fort.<N>`, in the mode the first statement on that unit implies: a WRITE connects it `w+` and truncates it, while a READ connects it `r+` through `_ffc_unit_file_read`, preserving the existing bytes and creating the file empty when absent so the read reaches end of file instead of failing to open (a READ that connected `w+` truncates the file it came to read, then reports it empty and exits 0, destroying data). An unhandled end-of-file (no `iostat=`, no `err=`, no `end=<label>`) is NOT yet fatal: gfortran reports `Fortran runtime error: End of file` and exits 2, while ffc falls through with untouched destinations and exits 0. Pinning it needs a consumed-byte signal per statement, because `feof` alone also becomes true after a successful read of a final record that has no trailing newline, and the existing per-item success flags are clear for a genuinely empty file - each signal alone breaks parity in the opposite direction. `inquire(file='literal', exist=e[, size=n][, iostat=i])` queries the filesystem; `inquire(unit=u, opened=o[, exist=e][, size=n][, iostat=i])` queries the runtime connection and byte size. `size=` targets may be default or 8-byte integers. A formatted (non-list-directed) character/logical read (an `A`/`L` edit descriptor reads a fixed-width span rather than a whitespace token, which this fscanf-based reader does not implement), `advance='no'`, and namelist array/derived-type members are not yet supported. `read(u, nml=group)` scans the unit for the `&GROUP` header and then assigns each `NAME = value` pair to the group member of that name: group and member names match without regard to case, members may appear in any order, members absent from the file keep their current value, and scalar integer, real, logical, and fixed-length character members are converted from the value text; `iostat=` reports -1 when the group header or its terminator is not found before end-of-file and 5010 for an unknown member name or a value that does not convert, leaving the members unchanged (#436). A character-valued I/O specifier (`STATUS=`, `ACCESS=`, `ACTION=`, `FORM=`, `POSITION=`, `BLANK=`, `DELIM=`, `PAD=`, `ADVANCE=`, `ASYNCHRONOUS=`, `DECIMAL=`, `ROUND=`, `SIGN=`, `ENCODING=`, `IOMSG=`, ...) on `OPEN`/`CLOSE`/`INQUIRE`/`REWIND`/`READ`/`WRITE` is rejected with a "must be of type CHARACTER" diagnostic when given a numeric or logical literal value (`status=1`, `advance=5.`, `access=.false.`). A list-directed `print` item may be an I/O implied-do, `print *, (expr, i = lo, hi[, step])`, whose trip count folds at compile time; it writes one list-directed item per iteration. |
| Arrays | A rank-1 local automatic array whose extent is a runtime expression (`integer :: a(n)` or `real :: a(0:n)` inside a procedure, where `n` is a dummy argument, host, or COMMON value the compiler cannot fold to a constant) allocates dynamic storage sized by the runtime element count; element read/write, `size`, `sum` (integer), `lbound`/`ubound` (honouring a constant lower bound), whole-array `print`, whole-array scalar broadcast (`a = expr`), and whole-array copy from another same-kind rank-1 array (`a = b`), and whole-array assignment from a non-implied-do array constructor (`a = [e1, e2, ...]`, stored into the extent captured on entry) walk a genuine runtime loop over that count for `integer`, `real(4)`, `real(8)`, and `logical` element types; elementwise runtime arithmetic (`a = b + c`), `integer(8)`/`integer(1)`/`integer(2)` element kinds, and a runtime (non-constant) lower bound stay unsupported. Fixed-size arrays of rank 1 through 7 with compile-time bounds for `integer`, `real` (kind 4), `real(8)`, and `logical` element types. Logical arrays occupy `integer(4)` slots; element write/read, scalar broadcast, whole-array copy, and `print` (`T`/`F`) work for rank-1 and rank-2. Scalar integer parameters and explicit `lower:upper` bounds are supported. Rank-1 arrays support element assignment, element reads, `print`, `stop`, counted-loop subscripts, whole-array assignment from an array constructor (`a = [e1, e2, ...]`, element count must match the declared size), including typed constructors (`[integer :: ...]` truncates real literals toward zero, `[real :: ...]` promotes integer literals) and integer/real implied-do constructors (`[(i*i, i=1, n)]`, bounds and step fold at compile time), whole-array assignment and elemental `+`, `-`, `*`, `/`, `**` (real base with any real exponent via libm `pow`/`powf`; integer base with a non-negative integer literal exponent) between conforming arrays, an array constructor used as an rvalue operand alongside another array in the same expression (`a = b + [1, 2, 3]`), unary minus, and a general scalar expression (not just a literal or bare identifier, e.g. `a = real(i)`) broadcasting to every element, whole-array elemental `max`/`min` of two conforming default-kind integer or real arrays (`c = max(a, b)`), and a relational comparison (`==`, `/=`, `<`, `<=`, `>`, `>=`) between two conforming default-kind integer or real arrays assigned to a logical array (`mask = a > b`); the comparison result is materialized through a branch-and-select rather than a stored flag, since this backend miscompiles a raw comparison result written straight to memory. Whole-array `.not.` of a conforming logical array or logical-array expression (`a = .not. b`, `a = .not. (b > c)`) is supported, materialized through the same branch-and-select. Scalar `size`, `sum`, `product`, `maxval`, `minval`, `dot_product`, `lbound(a, dim)`, `ubound(a, dim)`, `count(mask)`, `any(mask)`, `all(mask)` are supported. Rank-1 and rank-2 array sections with compile-time integer bounds are accepted as rvalues in standalone list-directed `print` and whole-array copy/arithmetic when shapes conform. Rank-2 arrays support declaration and scalar element access through `a(i,j)` for reads, writes, `print`, `stop`, argument passing, whole-array copy, whole-array elemental `+`, `-`, `*`, `/`, and unary minus over conforming shapes (or against a scalar broadcasting from either side), scalar `size`, `sum`, `product`, `maxval`, `minval`, `matmul`, `transpose`, and `reshape`; `shape(a)` can be assigned to a rank-1 integer array target. `reshape(source, shape)` also lowers as a rank-1 or rank-2 declaration initializer (`real :: b(3, 2) = reshape([...], [3, 2])`); the shape entries may be integer `parameter` constants, and an integer source (literal or `parameter` array) converts elementwise to a real target kind. The `shape` argument may also be `shape(X)` naming a declared array whose static extents supply the target shape (`s = reshape(arr, shape(s))`), and the `reshape` arguments accept keyword form (`reshape(source=..., shape=..., pad=..., order=...)`). An `order` actual is supported as a compile-time constant integer array that permutes the target dimensions (`reshape(src, [3, 2], order=[2, 1])` fills with the second dimension varying fastest); an `order` that is not a permutation of the target dimensions, and a negative extent in a constant `shape`, are rejected with a diagnostic. The SOURCE may also be a rank-one array expression such as `shape(x)`; when the requested shape has zero elements the result is the standard zero-sized array and no SOURCE element is read, and when SOURCE has fewer elements than the result the remaining elements come from PAD, cycling in column-major order. Whole-array reductions of a rank-2 source along one dimension into a rank-1 target are supported for `sum`/`product` over a stored default-kind integer or real array, `norm2` over a stored real array (`r = norm2(c, dim=1)`), and `count`/`any`/`all` over a stored logical mask or an elementwise relational comparison (`s1 = sum(a, 1)`, `c = count(a > 3, dim=2)`, `m = any(a == b, 1)`), with a compile-time `dim` of 1 or 2. Arrays of rank 3 through 7 support declaration with compile-time bounds (literal or integer parameter, including explicit `lower:upper`), scalar element read/write via column-major addressing `a(i, j, k, ...)`, scalar broadcast, whole-array copy, whole-array elemental `+`, `-`, `*` over conforming shapes, whole-array `print`, `lbound(a, dim)`/`ubound(a, dim)`, `size(a[, dim])`, and `sum`; array sections, `matmul`, `transpose`, and `reshape` stay rank-1/rank-2 only. Runtime bounds checks are not emitted. An `integer/real/logical, allocatable :: a(:)` or `a(:,:)` declaration lowers to a zero-initialised 200-byte canonical array descriptor; `allocate(a(N))`/`allocate(a(M,N))` and `deallocate(a)` are supported (single variable, one or two dimensions, default lower bound). The element byte stride follows the kind: 4 for `integer`/`real(4)`/`logical`, 8 for `real(8)`. Scalar element access on an allocated 1-D or 2-D integer, real, or logical allocatable is supported for reads and writes (`a(i)`/`a(i,j)` as an rvalue and as an assignment target, including inside counted `do` loops), computing the address from the descriptor at runtime, and a logical element or whole array prints as `T`/`F`. Whole-array assignment from an array constructor (`a = [e1, e2, ...]`) is supported for 1-D integer, real, and logical allocatables: the old allocation is freed, fresh storage is allocated to match the constructor length, and elements are stored in order (auto-reallocation). A named constant declared with a single `(*)` dimension and a non-implied-do array constructor initializer (`integer, parameter :: a(*) = [1, 2, 3]`) takes its extent from the initializer's flattened element count rather than a caller's actual, then declares and stores like a fixed-size array of that extent. Whole-array `print` (`print *, a`) is supported for 1-D integer, real, and logical allocatables regardless of whether the most recent allocation extent is a compile-time constant or a runtime value: a runtime-only extent (`allocate(a(n))` with `n` a variable) reads the extent back from the descriptor and prints each element through a counted loop. `size(a)` and integer `sum(a)` likewise fall back to the descriptor extent for a runtime-sized 1-D allocatable. Any rank-2 allocatable still leaves whole-array print unsupported. Whole-array copy between conforming rank-1 integer allocatables is supported. A constant-extent rank-1 integer allocatable also supports elementwise addition of two allocatables and self-referential scalar multiplication. Elementwise arithmetic on a rank-2 allocatable is not yet supported. An assumed-shape dummy (`integer/real/logical, intent(...) :: a(:)` or `a(:,:)`) binds to the actual's base address; its extent is recovered from the caller's whole-array actual, which must have a compile-time size. The actual's declared bounds may name caller-scope integer `parameter` constants (`dimension(n)`), which fold from their declarations in the unit even when they are out of the callee's scope. This works both for procedures contained in a program and for module procedures. With that extent the dummy reuses the fixed-array machinery: element read and write, `size(a)`, `size(a, dim)`, `lbound(a, dim)`, `ubound(a, dim)`, `sum`, whole-array `print`, and rank-2 column-major addressing all work; inside a module procedure the element access is recognised from the symbol table even though FortFront leaves the usage node unflagged. A contiguous rank-1 array-section actual with compile-time bounds also binds a rank-1 assumed-shape dummy: a stride-1 slice of a rank-1 array (`call sub(a(2:4))`) or a whole leading dimension of a rank-2 array (`call sub(m(:,j))`), for integer, `real` (kind 4), and `real(8)` elements. The dummy's extent folds from the same section, and the caller passes the address of the section's first element, so `size`, element read/write, and `sum` view the caller's storage in place. A non-contiguous section (a row `a(i,:)`, a non-unit stride, or a rank-2 section), or an array constructor is rejected with a diagnostic. Fixed-size rank-1 and rank-2 `character(len=N)` arrays with a compile-time length and extent are supported: each element is stored as a pointer to a blank-padded string of the declared length. Element assignment from a character literal or a `//` chain of literals (`a(i) = "text"`, blank-padded or truncated to length N), element `print` (`print *, a(i)`), and whole-array `print` (`print *, a`, one leading list-directed space then the elements with no inter-element separator) all work, including runtime (loop-variable) subscripts and rank-2 column-major addressing. Array-constructor, scalar-broadcast, and `parameter` initialisers are supported, with values padded or truncated to the element length. A whole-array assignment from a non-implied-do array constructor (`a = ["ab", "cd"]`, including an inferred Lazy Fortran binding) folds each element to a literal text and stores it into the matching slot, padded or truncated to the element length; the element count must match the declared extent. A rank-1 fixed-length `character(len=N), intent(in)` or `intent(inout)` assumed-shape dummy (`x(:)`) bound to a whole contiguous fixed-length character array actual is supported (#348): the caller passes the canonical array descriptor with `element_size=N`, `element_type=ARRAY_ELEMENT_CHARACTER`, and the actual's extent, the callee borrows the storage (writes through an `intent(inout)` dummy are visible to the caller), element access `x(i)` reads the N-byte slice at `base+(i-1)*N`, and `size(x)` reads the descriptor extent; one callee serves actuals of different extents in the same program. Allocatable character array actuals (whose storage is still per-element pointers), character array sections, `len=*`/deferred dummy lengths, rank-2+ character dummies, and character array results are rejected with a diagnostic naming the missing piece. A `character(len=N), allocatable :: a(:)` (fixed length, rank-1 only) declares the same way as the numeric allocatables; `allocate(a(N))` mallocs an `[N x ptr]` slot buffer and blank-fills every slot to the declared length (when N is a compile-time constant), `a(i) = "text"` stores a materialized literal's pointer into the runtime-addressed slot, and element `print`/whole-array `print` reuse the fixed-array string print path. Whole-array constructor and scalar-broadcast assignment, and rank-2, character allocatables are rejected with a diagnostic. A deferred-length rank-1 character allocatable supports allocation with an explicit character length, element read and write, element and whole-array print, `allocated`, and `deallocate`. A scalar `integer/real/logical, allocatable :: x` (no array spec, #265 W11) starts unassociated; `allocate(x)` mallocs a typed slot and `deallocate(x)` frees it, reusing the pointer read/write/print machinery. `allocate(x, source=<expr>)`/`mold=<expr>` on a scalar allocatable accepts any expression (not just an identifier) as the source value; SOURCE stores the value, MOLD leaves it undefined. A scalar allocatable derived variable (`type(t), allocatable :: x`) starts unassociated with no storage; a bare `allocate(x)` or `allocate(t :: x)` mallocs one instance and runs the type's default initialisation, adopting the heap pointer as the instance base so component read/write (`x%field`), `allocated(x)`, whole-scalar copy (`y = x`), auto-allocation on assignment to an unallocated target (`x = t(...)`), `move_alloc(x, y)` (a compile-time pointer hand-off), and `deallocate(x)` manage it; the heap instance may itself hold allocatable array components (`allocate(x%c(n))`). A pre-bound allocatable derived function result reuses its caller-supplied storage rather than a deferred heap slot. A rank-1 or rank-2 allocatable array dummy argument (`intent(in)`/`out`/`inout`) is passed as the caller's own 200-byte canonical array descriptor address, so `allocate`/`deallocate`/element writes inside the callee are visible to the caller. Fixed-size rank-1 and rank-2 `integer(1)`/`(2)`/`(8)` arrays support element assignment, element reads, scalar broadcast (`a = 7_8`), array-constructor initialisers, whole-array `print`, and `stop`; whole-array arithmetic and the reduction intrinsics (`sum`, etc.) on these kinds are not yet supported. Fixed-size rank-1 and rank-2 `complex`/`complex(8)` arrays store the real and imaginary components in two parallel component arrays; element assignment (`a(i) = expr`) and reads support `+`, `-`, `*`, `/` between array elements and a single-element `print` (`print *, a(i)`). Whole-array assignment between conforming complex arrays lowers elementwise: `+`, `-`, `*`, `/` (`c = a + b`), whole-array copy (`c = a`), and scalar broadcast of a complex literal or `cmplx()` value (`c = (1.0, 2.0)`); each element evaluates its re/im pair and stores into both component arrays. Whole-array `print`, array-constructor and scalar initialisers, whole-array intrinsic folds such as `conjg(a)`, dummy arguments, and assumed-shape/assumed-rank complex arrays are rejected with a diagnostic. A rank-1 assumed-shape dummy of a *subroutine* whose actual is a rank-1 allocatable of runtime extent (no compile-time-foldable shape) is supported through a hidden i64 extent argument (W2): `size(a)`, `size(a,1)`, `ubound(a,1)`, element read/write, a `do` loop bound by `size(a)`, and `sum(a)` over integer elements all read the runtime extent. An assumed-shape dummy whose actual is an array constructor, a rank-2 dummy with a runtime-only actual, a *function's* (not subroutine's) assumed-shape dummy with a runtime-only actual, and `sum`/`product`/`maxval`/`minval` over non-integer runtime-extent elements are rejected with a diagnostic. An assumed-size dummy (`a(*)` or `a(n1, ..., *)`, dummy arguments only, up to rank 7) folds its leading dimensions at compile time and binds to the actual's base address; the trailing dimension carries no extent, so element read and write and `lbound(a, dim)` on any dimension work, but `ubound`/`size` on the trailing dimension, whole-array operations, and passing the dummy on to a further assumed-shape or allocatable dummy are not supported. A character array element (`arr(i)`) is also usable as a character expression: as an operand of a relational comparison (`arr(i) == "A"`, blank-padded lexical ordering) in an `if` condition, and anywhere a scalar character expression is accepted (assignment source, `//` operand, intrinsic argument). A contained or module function may return an `integer/real/logical, allocatable :: r(:)` (or `r(:,:)`) result: the callee is lowered as a void subroutine taking a zeroed 200-byte canonical array descriptor as its leading hidden pointer, `allocate`/constructor/broadcast inside the body writes through it, and `lhs = fn(...)` frees the destination's prior storage and moves the returned descriptor into `lhs`. When the body fixes the extent with a compile-time constant (an array constructor or a constant-extent `allocate`), that extent propagates to `lhs` so `size`, indexing, and whole-array `print` of `lhs` work; a runtime-only extent leaves those on their existing unsupported diagnostic. Character-element, derived-element, and higher-rank allocatable results, and consuming an allocatable result anywhere other than a whole-variable assignment, are not yet supported. An array constructor written without a type-spec has one element type: literal values of differing intrinsic type (`[1, 2.5]`, `[1, 2, .true.]`) are rejected with a diagnostic rather than converted silently, except in Lazy Fortran, where a mixed integer/real constructor still promotes to real.  |
| Pointers | Scalar integer, real, and logical `pointer` and `target` (#245 slice B3a). A `target` local lives in a stable memory slot. Pointer assignment `p => t` makes the pointer address that slot; reads and writes through `p` dereference it, so a write through `p` mutates the target and a later write to the target is seen through `p`. `associated(p)` (one-argument form) and `associated(p, t)` (two-argument form, #245 B3c) report straight-line association state; `nullify(p)` disassociates. The two-argument form compares the compile-time address operand in `p`'s symbol against the named target; it folds to a constant with no emitted code. `procedure(...), pointer :: fp` (#245 B3d) allocates a `ptr` alloca slot; `fp => my_func` stores the function address into it; a call through `fp` loads the slot and dispatches via an indirect `LR_OP_CALL`. Rank-1 and rank-2 fixed-size `integer`/`real`/`logical`/`complex` (`complex`/`complex(8)`) `pointer`/`target` arrays support whole-array `p => t` aliasing: the pointer adopts the target's base address, per-dimension shape, and element kind (for complex, both the real-part and imaginary-part component array bases), so element read/write, `lbound`/`ubound`, whole-array `print`, and `size` through `p` reach `t`'s storage. A local (non-dummy-argument) pointer/target array is supported; a pointer/target array declared as a dummy argument is not yet supported. A contained function whose result variable is declared `integer`/`real`/`logical`, `pointer` returns the target address itself (#407): the LIRIC function returns `ptr`, no pointee storage is copied, and `p => f(...)` binds that address into `p`, so a write through `p` mutates the callee's target. A result that stays disassociated (or is set by `r => null()`) returns a null pointer, and `associated(p)` on a pointer bound from such a call compares the returned address against null at run time instead of folding a compile-time flag. Returning the address of a local automatic target is rejected with `pointer result target does not outlive the function`. Passing a pointer array as an actual argument, pointer bounds remapping (`p(lo:hi) => t`), a pointer assignment whose right side is an array section rather than a whole array, pointer array and derived-type function results, pointer components in derived types, scalar character pointers, and conditional re-pointing across branches are not yet supported. `allocate(p)` on a scalar pointer gives it fresh heap storage and marks it associated. |
| Typed scalar procedure-pointer results | A typed `procedure(...), pointer` call to one statically resolved same-unit scalar function uses the target ABI: integer returns use `i32`, default-real returns use `f32`, and `real(8)` returns use `f64`. The direct LIRIC `real(8)` slice requires one direct target assignment outside control flow; unresolved, incompatible, generic, and flow-sensitive targets remain explicit refusals. |
| Polymorphism | An unlimited-polymorphic `class(*)` dummy is supported: a scalar actual (integer, real, or logical) is boxed into a `{void* data; i64 type_id}` descriptor passed by reference. Whole, nonallocatable rank-1 through rank-4 arrays of default integer, default real, or `real(8)` also bind to assumed-shape `class(*)` dummies through the canonical descriptor; its type id lets `select type` distinguish default real from `real(8)`. Logical arrays, sections, allocatable arrays, and pointer/target arrays remain explicit refusals. `select type` on a `class(*)` selector (both `select type (v)` and `select type (a => v)`) dispatches on the runtime type id: each `type is (integer|real|logical)` arm runs when it matches with the associate name rebound to the concrete value, and `class default` runs when none match. A `class(t)` scalar dummy is passed as the canonical scalar class descriptor (`docs/RUNTIME_ABI.md`), which carries its declared type identity, its dynamic type identity, and borrowed ownership; the dynamic identity is preserved when the dummy is handed on to another `class(t)` dummy. An actual whose declared type is neither `t` nor an extension of `t` is rejected. `select type` on such a selector dispatches from that runtime identity: the identity is loaded once, `type is (u)` matches the exact type `u`, `class is (u)` matches `u` and every extension of it, and `class default` runs when nothing matches. Guards are evaluated in the order Fortran 2018 11.1.11.2 prescribes - every `type is` guard first, then the most specific `class is` - independently of the order they were written in, and inside an arm the associate name aliases the selector's storage with its declared identity narrowed to the guard's type. Two guards naming the same type, and a guard naming a type outside the selector's declared hierarchy, are rejected. A `class(t)` local (non-allocatable, non-pointer) still resolves statically, since its dynamic type is its declared type. `class(*)` locals, `class(*)` derived-type guards, dynamic dispatch on an allocatable polymorphic object, and assumed-rank `select rank` (see the `select rank` row) are unsupported. A `class` (polymorphic) entity at main-program or module scope that is neither allocatable nor a pointer is rejected ("must be dummy, allocatable or pointer"). An `elemental` procedure with a scalar `class(t)` dummy may also be called with a whole fixed-size derived array actual: the call is applied elementwise at the actual type's own element stride, so an extension of `t` passes its element base address per element. An actual whose declared type is neither `t` nor an extension of `t` is rejected with a diagnostic. |
| Derived types | An empty or behavioral-only type (no data components, e.g. a bare `type :: t; end type` or a type carrying only a `contains` type-bound-procedure block) registers with a single hidden i32 placeholder slot, so `type(t)`/`class(t)` declarations, type-bound dispatch, allocation, and extension resolve against it instead of failing to register. Simple program-scope derived type definitions with scalar integer, real (`real`, `real(real64)`), logical, `c_ptr`, and fixed-length character (`character(len=N)`) components, plus fixed-size rank-1 integer, real, and logical array components (`integer :: a(N)`, `real :: r(N)`, `logical :: f(N)`, N a literal or integer parameter). Each array element occupies one i32 slot, except a `real(real64)` element which spans two, so element addressing scales the index by the slot width. A character component occupies `ceil((N+1)/4)` i32 slots, with a NUL terminator in the spare byte. Scalar variables of those types are supported. Fixed-size arrays of derived-type instances (`type(t) :: arr(N)`) with element-component access (`arr(i)%comp`) are supported, including rank-2 (`type(t) :: g(2,4)`, `g(i,j)%comp`), which addresses column-major within the flat slot storage. A derived array is one symbol however the declaration is reached, so a derived-array dummy (`type(t), intent(inout) :: x(1:4)`) binds the caller's storage instead of colliding with the parameter. A whole derived array and a contiguous section of one (`g(1:2,3)`, `arr(2:3)`) pass by reference to an explicit-shape derived dummy, which views the caller's elements in place; a non-contiguous derived section (`g(2,1:4)`) still declines. An array whose elements carry allocatable components passes the same way (#406): the outer array is the caller's contiguous element block, and each element's component descriptor stays owned by the actual, so the dummy borrows it and reads `size(arr(i)%comp)` and `arr(i)%comp(j)` through the caller's heap data. A rank-1 or rank-2 assumed-shape derived dummy (`type(t) :: arr(:)`, `arr(:,:)`) binds the same storage and takes its shape from the whole-array actual at the call site; a shape that cannot be recovered there is rejected. `size()` of a derived array reports its element count, not its slot count. An actual whose declared type differs from that of a `type(t)` dummy is rejected, and writing an element component through an `intent(in)` derived dummy (`arr(i)%comp(j) = ...`) is a variable-definition-context diagnostic. A contained function may return a whole derived value (`q = make_point()`), passed via a hidden result-address argument. Component assignment, component reads, array-component element access (`x%a(i)`), whole-component assignment from an array constructor (`x%v = [1, 2, 3]`), scalar broadcast (`x%v = 7`), whole-component copy (`y%v = x%v`), reading the whole component into a conforming plain array (`a = x%v`), `print`, and `stop` are supported. Reading, writing, comparing (`==`/`/=`/`<`/...), concatenating, printing, and passing as an actual argument to a `character(len=*)` dummy a fixed-length character component (`x%name`) are supported, matching gfortran's blank-padded fixed-length semantics. A scalar nested derived component (`type(inner) :: c` inside an outer type) lays the inner type's slots inline and is accessed to any depth through its leaf scalar (`x%c%field`, `x%mid%inner%value`); the inner type may itself carry array components reached as a whole instance, but indexing an intrinsic array component through a nested base (`x%c%v(i)`) is not yet supported. A fixed-size array of derived components (`type(inner) :: arr(N)` inside an outer type, rank-1 or rank-2) lays each element's inner slots inline (spanning `N` inner instances); an element is selected by subscript and its fields reached through the chain (`x%arr(i)%field`), including deeply nested subscript chains (`obj%w(1)%z(2)%y(3)%leaf`) and an allocatable-array leaf reached through them (`allocate(obj%w(1)%z(2)%y(3)%x(n))`, `size(...)`). Component defaults and allocatable-descriptor nulling propagate to every element of the array, not just the first. A rank-1 allocatable array of a derived element type (`type(inner), allocatable :: c(:)`) lays the same inline 16-byte descriptor; `allocate(x%c(n))` `calloc`s `n` zero-initialised inner instances (so each element's own allocatable-component descriptors start unallocated), `x%c(i)%field` element-component access loads the component data pointer and steps in by whole inner instances before adding the field slot, and `allocated(x%c)`, `size(x%c)`, and `deallocate(x%c)` manage the descriptor. These stack through several heap indirections (`obj%z(i)%arr(j)%arr(k)`) since an inner element may itself hold an allocatable derived or intrinsic allocatable array component; `class(inner)` array components share this monomorphic path. Non-zero scalar component defaults on heap elements, whole-component assignment of a derived array, and allocatable derived array dummy arguments remain unsupported; pointer arrays of derived components and genuinely polymorphic `allocate(..., source=)` still decline. Default initialisation propagates through nested components: an inner type's own scalar component defaults materialise in an outer instance (`x%c%field` reads the inner default, not zero), and a nested component may carry a bare inner-type default-constructor initialiser (`type(inner) :: c = inner()`), which is equivalent to that default initialisation; an argument-bearing nested initialiser stays unsupported. A bare argumentless structure constructor (`v = t()`, or a `type(t) :: v = t()` initialiser) applies the type's default initialisation, including for a type with nested components that the argument-storing constructor path cannot build. A derived value passes to a `type(t)` dummy by reference (the address of its component storage). A module-defined derived type resolves inside that module's procedures: a `type(t)` dummy (`intent(in)`/`out`/`inout`), local, or whole-derived result uses the same component layout as a program-scope type. A non-overridable type-bound binding (`procedure :: m => impl`) is callable as `obj%m(args)`, lowered to a direct `impl(obj, args)` with the object as the first argument (default `pass`); a `pass(name)` binding routes the object to the named dummy's position instead. A single scalar `final` binding is modelled: the named procedure is called once with the value's storage address when an owned scalar value of the type reaches the end of its lifetime, that is when the procedure owning a local derived variable ends execution, and at `deallocate` of an owned allocatable scalar before the storage is released. A dummy argument borrows the caller's storage and is never finalised there, and a moved-from or already deallocated allocatable has no address left to finalise. Array finalisation, inheritance override dispatch, finalisation on abnormal termination, and a type declaring several `final` bindings (ambiguous for the scalar case) stay rejected. Single inheritance (`type, extends(parent) :: child`) is supported: the child lays the parent's components first then its own (parent-first layout), so an inherited parent component is reachable on a child instance (`child%parent_comp`), an inherited array component keeps its element count, and a parent type-bound procedure is callable on a child instance through the inherited static binding. The parent must be defined before the extending type, and a child that declares its own type-bound procedures (override/extension) is not yet supported. A whole-derived scalar assignment copies one instance into another of the same type slot-by-slot (`y = x`). A scalar structure constructor whose components are all scalar `integer`/`real`/`logical`/fixed-length character stores its positional arguments into the target's slots (`x = t(1, 2.5, .true.)`, `x = person_t("Ada", 7)`); a component omitted from the constructor keeps its compile-time default, and inherited components construct in parent-then-child order. The same constructor also initialises a scalar derived variable at its declaration (`type(t) :: v = t(1, 2.5)`), materialised as an initialisation store into the fresh instance; a program-scope scalar derived `parameter` with a constructor initialiser (`type(t), parameter :: p = t(2, 3)`) lowers through the same initialised-instance path. A scalar `integer`, default-`real` (f32), `real(real64)`, `logical`, fixed-length `character(len=N)`, or `type(c_ptr)` (`c_null_ptr` only) component default initialiser folds into the type's compile-time slot bytes and materialises when an instance is default-initialised, and when a structure constructor omits that component. A non-constant or type-incompatible default is rejected with a component-initializer diagnostic. A scalar allocatable component of intrinsic numeric or logical type (`integer, allocatable :: v`, also `real`/`real(real64)`/`logical`) lays an inline 8-byte data pointer in the instance (two i32 slots), null on default initialisation; `allocate(x%v)` mallocs a typed slot and stores the pointer, `x%v` reads and writes dereference it, `allocated(x%v)` (in a condition) tests the pointer, and `deallocate(x%v)` frees the slot and restores the null pointer. A rank-1 allocatable array component of intrinsic numeric or logical type (`integer, allocatable :: v(:)`, also `real`/`real(real64)`/`logical`) lays an inline 16-byte descriptor (an 8-byte data pointer at byte 0 plus an i64 element extent at byte 8, four i32 slots), null on default initialisation; `allocate(x%v(n))` with a runtime extent mallocs `n * elem_size` bytes and records the pointer and extent, `x%v(i)` element read/write offsets through the data pointer (lower bound 1), `allocated(x%v)` tests the pointer, `size(x%v)` reads the stored extent, and `deallocate(x%v)` frees the data and nulls the descriptor. Whole-component assignment reallocates the component to the right-hand side extent and stores each element: from an explicit array constructor (`x%v = [1, 2, 3]`) or from a whole plain-array or allocatable variable of compile-time extent (`x%v = test`); any current data is freed first, so a re-assignment resizes. `sum(x%v)` over a whole integer component reduces through a runtime loop over the stored extent, and `all`/`any` of an elementwise integer comparison between a whole component and a conforming array (`all(x%v == a)`, `any(x%v /= a)`) reduces over the array's static extent. A scalar-broadcast right-hand side, a whole-component read into a plain array, a real/logical `sum`, other reductions, and passing the component as an actual argument stay unsupported and decline gracefully. A constructor with a nested-derived, array, or `c_ptr` component argument, a keyword (`name=value`) argument, or whose type name is overloaded by a generic interface or contained function, falls back to the unsupported diagnostic rather than mis-constructing. A scalar allocatable deferred-length character component (`character(len=:), allocatable :: s`) lays the canonical 16-byte character descriptor inline (data pointer at byte 0, i64 length at byte 8, four i32 slots), null and zero-length on default initialisation; `x%s = expr` allocates `len+1` bytes, deep-copies the right-hand side bytes, NUL-terminates the spare byte, and frees the previously owned buffer exactly once, so re-assignment resizes; reading, `len(x%s)`, comparison, concatenation, and `print` follow the stored length; a whole-derived copy (`y = x`) re-owns the destination's buffer so the two values stay independent, releasing the destination's own data first; `allocated(x%s)` tests the data pointer and `deallocate(x%s)` frees it and clears both descriptor halves, so a repeated `deallocate` is a no-op rather than a double free. Type parameters, pointer components, character array components, and array-component default initialisers are unsupported. |
| Class-star assumed-shape array boundary | Whole rank-1 through rank-4 default `integer`, default `real`, or `real(8)` actuals bind to `class(*)` assumed-shape dummies through the canonical 200-byte descriptor. `select type` preserves borrowed extents and strides and distinguishes default real from `real(8)`. Logical and other kinds, sections, allocatable arrays, pointers/targets, and global ownership remain exact refusals. Independent gfortran differential and refusal oracles are `test_session_class_star_assumed_shape_compiler` and `test_session_class_star_rank2_assumed_shape_compiler`. |
| CLI | `-o <file>`, `-c`, `-I <dir>` (the include directories are searched for `.fmod` module artefacts on `use`), `--backend isel\|copy-patch\|llvm` (selects the LIRIC session codegen backend; copy-patch is used when omitted, and `llvm` requires a LIRIC built with the LLVM backend), `--json` (emits failed compiler diagnostics as JSON on stderr), and positional `.o` link inputs. The source file may appear at any positional slot. Text diagnostics use `file:line:column: error:` on stderr. Two-file separate compilation works: `ffc -c m.f90 -o m.o` then `ffc main.f90 m.o -o main`; the linked object's directory is also searched for its `.fmod`. Because module exports are compile-time constants and layout-only types, they fold into the program and the emitted executable is self-contained. |
| Module procedures | A module that `contains` procedures compiles either accompanied by a program unit or as a bare module-only unit (lowered to a no-main object): each module procedure is emitted under the mangled symbol `__<module>_MOD_<name>` (gfortran convention), so two modules may define a procedure of the same name without colliding, and calls through `use` resolve to the mangled symbol. A self- or sibling-call inside a bare module procedure resolves, so a recursive module function lowers. Integer, real, and logical dummy and result types are supported; a `logical`-valued module function called from a program in the same file resolves and prints as `T`/`F`. An `integer(8)` result returns through the i64 ABI (a value wider than 32 bits round trips), and an `integer(8)` scalar dummy is passed by reference at its native width; a call site whose result is bound to an `integer(8)` variable resolves through the i64 call path. Character dummy types use the same descriptor ABI as contained procedures. A deferred-length (`character(len=:)`) or runtime-length (`character(len=len(arg))`) character result returns through the deferred descriptor ABI and is callable and printable from a program in the same file; the deferred-character call site resolves the module-mangled symbol. A fixed compile-time-length character result (`character(len=N)`) stays unsupported (the descriptor return does not pad short assignments). A module procedure that itself `contains` an internal procedure is lowered: the internal procedures are emitted as flat functions under their plain Fortran names and calls inside the containing procedure resolve to them, the same flat-emission model used for program-contained procedures (no host association of the containing procedure's local variables). Across separate compilation a module subroutine, or an integer function, whose dummy arguments are all supported by-reference scalars (integer, real, or logical) is recorded in the `.fmod` with its per-argument kinds; a program that `use`s the module resolves the call to the mangled symbol, passes the arguments by reference with each actual materialised at the recorded kind, and links against the module object. Each separately compiled object namespaces its per-unit `.ffc.*` string, format, and character content globals by a hash of its output path, so linking a module object beside the program (or beside sibling module objects) no longer merges colliding globals and every unit keeps its own literals (#284). A named generic interface whose specifics are all such exportable procedures is recorded in the `.fmod` (its generic name and the specific names it resolves to); a program that `use`s the generic name (even through an `only:` list that names just the generic) resolves each call to the specific matching the actual's first-argument kind and links to it. A module that exports only contained procedures (no declaration part) still writes a `.fmod` so a using unit resolves it. |
| Procedure-only units | A source holding only top-level (external) procedures compiles with `-c` to an object that defines no `main`, so it links beside a separately compiled driver; every procedure of the unit is emitted under its plain external symbol, including one defined after the procedure that calls it. A driver declares such a procedure through a host-level `interface` block: the signature types the call, the arguments lower by reference, and the symbol resolves at link time instead of being rejected as a missing body (an interface inside a procedure's specification part names a dummy procedure, and needs its body in the unit, only when the interfaced name also appears in that procedure's dummy-argument list; any other name it declares is external and links the same way). Requesting an executable from a procedure-only source is rejected with `no main program unit` rather than emitting a do-nothing `main`; a module-only source keeps its established no-main object and no-op executable. gfortran treats a procedure-only unit as compile only with an explicit `-c` (it refuses even `-o foo.o` without `-c`); ffc documents one superset: an output name whose suffix is `.o`/`.obj`/`.O` is also accepted as object emission without `-c`. Every other output name — dot-less, `.bin`, or none — is a link request refused with `no main program unit`, a nonzero exit, and no file written. An argument of 512 characters or more (the CLI path limit) is rejected as `command-line path too long` instead of being silently truncated. |
| Submodules | A single source file holding `module m` (declaring module procedures through interface bodies), one or more `submodule (m) s` units that implement them, and a program that calls through `use m` compiles. Each submodule extends its parent module's scope; its procedures are emitted under the parent's mangled symbol `__<m>_MOD_<name>`, so a call site resolves to the interface the parent declared regardless of which submodule supplies the body. Both the restated form (`module function f(x) result(y)` with its signature and declarations repeated in the submodule) and the separate form (`module procedure f` with the body only) are supported: the separate form inherits the dummy declarations, result variable, and function-versus-subroutine kind from the parent interface. A named generic interface in the parent module may name its specific through a module-procedure interface body (`interface gen; module subroutine impl(...); end interface`) rather than a `module procedure` statement; a call through the generic name resolves to that specific and links to the submodule body implementing it. A submodule whose parent module is absent from the compilation set is rejected with `submodule parent module not found`. Separate-file submodules (parent module in another `.f90`/`.fmod`) and nested submodule chains (`submodule (m:s) s2`) are not yet supported. |
| Modules | A module defining named constants, derived-type definitions, module-level scalar variables, and procedures compiles. Constants fold at use sites; types are layout-only. Module integer, real, and logical scalar variables are emitted as zero-initialised globals named `__<module>_MOD_<var>` (gfortran convention) and persist across calls; the `.fmod` artefact records each variable's kind so cross-file separate compilation loads and stores it at the right type. A fixed-size rank-1 module array variable of the same element kinds is emitted as one `[extent x elem]` global under the same mangled name; its extent may be a literal or a compile-time named-constant expression (`dimension(m)` with `integer, parameter :: m`), and a plain array-constructor initialiser (`integer :: a(3) = [1, 2, 3]`) folds into the global's static bytes. Host association inside module procedures and `use` (including `use, only:`) bind the shared global, so element access, whole-array assignment/reduction, and `size`/bounds inquiries all read that one storage. A rank-1/rank-2 module-scope `allocatable` array of those element kinds is emitted instead as a zero-initialised 40-byte descriptor global (data pointer plus bounds) under the same mangled name, so it starts unallocated and `allocate` (including the multi-object `allocate(a(n), b(m))` form, each target with its own extents), `deallocate`, `size`, and element access from module procedures and using units all share that one descriptor. Pointer/character/derived-element and rank > 2 module arrays stay a clean diagnostic rather than compiling. `ffc -c` on such a source writes a sibling `<modulename>.fmod` describing the exports (see `docs/RUNTIME_ABI.md` module artefact format); a source that defines several modules and no program compiles with `-c` to a single object with a `.fmod` per module beside it. `use <module>` resolves against an in-unit module or, failing that, a `<module>.fmod` found on the `-I` search path or the current directory. An intrinsic module (`iso_c_binding`, `iso_fortran_env`, ...) is recognised without a `.fmod`; any other unresolved module is a diagnostic. `use, only:` names and rename targets are checked against the in-unit or `.fmod` export records; a rename such as `local => remote` binds the local spelling while preserving the remote storage/linkage name. Module accessibility is honored: a bare `private`/`public` sets the default, `private`/`public :: name` overrides per name, and the attribute form (`integer, private, parameter`) marks a single declaration; a private symbol is not exported through `use`. A module-scope scalar variable of a registered derived type is emitted as a flat `[slots x i32]` global whose static bytes carry the type's compile-time component defaults (zero where a component has none); a using unit reads and writes its components through that global, including under a `use ..., alias => var` rename. An explicit structure-constructor initialiser (`type(t) :: v = t(2, 3)`) folds its compile-time integer arguments into the global's static slots, overriding the component defaults; an argument that is not a constant integer for an integer component keeps the initialiser unsupported. A scalar derived `parameter` initialised by such a constructor (`type(t), parameter :: p = t(2, 3)`) exports through the same slot global and binds as a derived reference in using units (honouring `use, only:`), rather than through the integer-only named-constant path. |
| Interfaces | An `interface` block declaring `bind(c)` functions or subroutines is registered (Fortran name, C name, argument and result kinds). Calls lower to a direct call on the C symbol: `value` dummies are passed by value, other scalar and array dummies by address, and a dummy of a `bind(c)` derived type as a pointer to the caller's storage, whose components sit at the natural C struct alignment. A plain (non-`bind(c)`) explicit interface declaring the signature of an external or module procedure is registered so the call type-checks and lowers its arguments by reference. When the real definition of that same procedure is present in the file (a top-level external function or module procedure of scalar integer, real, or logical result), the interface signature reconciles with the definition instead of colliding as a duplicate, and the call resolves to the real symbol for every scalar result kind. Operator interfaces are handled through the operator-overload table. A contained procedure declared `bind(c, name="...")` is emitted under that unmangled C symbol (so it links from other languages), and internal calls resolve to the same symbol. A named generic interface whose two specific procedures have indistinguishable dummy signatures (equal argument count with every position a known-kind scalar of identical type and kind) is rejected with an `ambiguous interfaces` diagnostic (F2018 C1514); a pair that differs in any position's type, kind, or array rank, or any position whose type/kind cannot be resolved statically, is left to normal lowering so a valid generic is never rejected. A `procedure(iface) :: p` declaration statement names a procedure with the referenced explicit interface rather than introducing storage, both at module level and inside a generic `interface` block, so a `procedure p` specific inside a named generic resolves to it and a direct call `p(...)` links to the external definition. A referenced interface name that is missing or incompatible is left to the frontend; ffc does not diagnose it. When an explicit-interface body and the real definition of a function share a name, they are reconciled onto the body-bearing definition only if their result signatures agree; a mismatch in result rank, base type, or `pointer` attribute is a genuine error and is rejected ("rank/type/POINTER attribute mismatch in function result between interface and definition"). |
| `common` / `block data` | Named and blank COMMON blocks with scalar `integer(4)`/`real(4)`/`real(8)`/`logical`/`complex(4)`/`complex(8)` members, plus 1D arrays of the numeric/logical kinds. Each block member is one LIRIC global keyed by block name and position (not spelling), so a program and a subroutine or `block data` unit sharing a block name alias the same storage even when their member names differ (F2018 8.10.3); the `common` statement may appear before or after its member's own type declaration. A `block data` unit's `data` statement values, including a whole-array form with no subscript (`data arr /v1, v2, v3/`, one value per element in declaration order), fold into the shared storage's static initialiser. Character members, EQUIVALENCE-linked members, and cross-unit layouts that split the same block offset differently (a scalar in one unit aliasing the interior of another unit's array, or otherwise disagreeing byte-for-byte) stay unsupported; the latter is not diagnosed and can miscompile (#1578). |

| Runtime reductions | Rank-1 through rank-4 runtime automatic arrays or assumed-shape dummies support scalar `sum(a)`, `product(a)`, `maxval(a)`, and `minval(a)` over default integer, `real`, or `real(8)` elements. Scalar `norm2(a)` also supports rank-1 through rank-4 runtime automatic arrays and assumed-shape real or `real(8)` dummies. A logical runtime mask supports scalar `count(a)`, `any(a)`, and `all(a)` through rank 4 for both automatic arrays and assumed-shape dummies. The lowering multiplies all available runtime extents and walks the contiguous column-major element count; typed identities match gfortran for empty runtime extents. Rank-5-and-higher reductions, non-default integer kinds, array-valued function masks and DIM forms remain explicit refusals with operation-specific diagnostics. The independent gfortran differential and refusal oracles are `test_session_runtime_count_compiler`, `test_session_runtime_any_all_compiler`, `test_session_runtime_extreme_compiler`, `test_session_runtime_norm2_compiler`, and `test_session_runtime_product_compiler`. |
| Runtime multi-retained sections | A runtime-bounded scalar broadcast into a rank-1 through rank-4 section, including multiple retained dimensions such as `a(2:n,1:m) = value`, computes the live section extent and column-major coordinates from the runtime descriptor. Array-valued RHS forms and unsupported noncontiguous or ambiguous sections remain explicit refusals. The independent gfortran differential oracle is `test_session_runtime_array_section_multidim_compiler`. |

List-directed `print *, (object, ..., i=lo, hi[, step])` and stdout
`write(*, *)` preserve every object's order and recurse through nested I/O
implied-do lists when bounds and strides fold at compile time. Formatted
multiple-object and nested I/O implied-do lists are explicit refusals: their
iterator requires format reversion that the current formatted helper does not
implement. Other READ/WRITE implied-do routes retain their existing refusals.
`test_session_io_implied_do_print_compiler` compares the supported objects
byte-for-byte with gfortran and checks the formatted refusal boundary.

The older compile-time-only assumed-shape section sentence in the Arrays row is
superseded for rank-1 sections of fixed, contiguous intrinsic rank-1 parents by
the descriptor-view boundary: compile-time or runtime bounds, including a
runtime negative stride, bind through a borrowed canonical descriptor carrying
the first selected element, live extent, and signed byte stride. Only a known
unit stride is marked contiguous. Sections of allocatable, pointer,
runtime-shaped, descriptor-backed, or already-strided parents, rank-2 or higher
sections, array constructors, derived-type runtime sections, and unsupported
kinds remain refusals; a runtime zero stride is diagnosed at execution with a
controlled status-2 error. Forwarding a whole pointer or already-strided
assumed-shape dummy to another assumed-shape dummy is also refused until
descriptor composition is implemented. The independent differential and refusal oracle is
`test_session_array_section_descriptor_compiler`.
Side-effectful user-function calls in section bounds are refused until triplet
operands are lowered once and reused.

Rank-one borrowed dummy element reads and writes use
the canonical descriptor's live byte stride. Positive and negative runtime
strides, shifted dummy bounds, changing extents, rank-two column actuals,
pointer association to a borrowed dummy, and caller-visible writes are
compared with gfortran in
`test_session_assumed_shape_section_compiler`.

The runtime-only assumed-shape reduction sentence in the Arrays row is
superseded by the dedicated Runtime reductions row above. The supported
boundary is scalar `sum`, `product`, `maxval`, and `minval` for default integer,
`real`, and `real(8)` rank 1-4 automatic and assumed-shape arrays. Scalar
`count`, `any`, and `all` work for logical
automatic and assumed-shape masks through rank 4. Scalar `norm2` works for
real and `real(8)` automatic and assumed-shape arrays through rank 4.
`MASK=` on `sum`, `product`, `maxval`, and `minval` accepts a scalar logical,
conforming logical array, numeric comparison, or logical combination of these
masks. Fixed and descriptor-backed arrays through rank 4 share the same typed
runtime loop; descriptor extents remain live across calls and reallocation.
Rank-1 descriptor inputs preserve shifted, strided, and reversed sections;
higher-rank inputs in this path require contiguous storage.
Empty selections return the Fortran identity, and the first selected extreme
replaces that identity even at the minimum representable integer.
Rank-5-and-higher runtime reductions, non-default integer kinds, array-valued
function masks, section masks, and DIM forms remain unsupported.

`MERGE` accepts nonliteral default integer, `real`, `real(8)`, or logical
scalar sources and scalar masks. Fixed-array expressions support conforming
array sources and scalar broadcasting in either source or mask, positional or
keyword arguments, and direct printing. Array assignments evaluate the entire
right-hand side before storing, preserving overlapping section sources.
General character and non-default integer `MERGE` expressions and array-result
kind conversions remain unsupported in this expression path.
`ABS` inside `sum`, `product`, `maxval`, and `minval` supports default integer
and both real kinds for fixed arrays, sections, and descriptor-backed numeric
arrays. `test_session_merge_reduction_oracle_compiler` compares these paths
against independently compiled gfortran programs over varying descriptor
extents, repeating every executable 20 times. The wider numeric regression
oracle is `tools/test_mask_reduction_merge_parity.py`.

## Unsupported categories

The full open issue list is on GitHub. Major categories tracked by long-
running tracker issues:

| Issue | Category |
| --- | --- |
| #53 | Allocatable arrays, descriptor layout, lifecycle, bounds. Slices: #184-#186. |
| #54 | Modules and separate compilation, including `.fmod` artefacts. Slices: #187-#190. |
| #55 | Fortran-aware scalar I/O runtime replacing the `printf` shim. |
| #56 | Generalised control-flow value merging (SELECT CASE fallthrough #180, derived-type IF merge #175, deferred-character IF merge #176). |
| #57 | Source locations and structured diagnostics. |
| #58 | FortFront compiler query boundary, replace arena reach-ins with public queries. |
| #59 | Standard- and Infer-mode conformance against the fortfront example corpus. |
| #167 | Self-hosting dependency map. |
| #173 | Upstream: FortFront compiler-API queries needed for self-hosting. |
| #174 | Upstream: LIRIC C-API capabilities needed for self-hosting. |

Static type-bound overrides are supported for a statically declared
`type(child_t)` receiver in `type, extends(parent_t) :: child_t`: a local
binding wins over the inherited parent binding for default `PASS` and `NOPASS`.
A scalar `class(base_t), pointer` may be explicitly allocated with a compatible
concrete type-spec (`allocate(child_t :: p)`); a default-`PASS` scalar
type-bound function call through `p` loads the allocated dynamic type's vtable
entry. The descriptor starts null/unassociated, records the concrete dynamic
type on allocation, and does not claim pointer ownership. Class-pointer arrays,
pointer reassociation, pointer deallocation/ownership/finalization, and
allocation of a finalizable pointer type remain rejected. A scalar
`class(base_t), intent(in)` dummy receives the same descriptor as a borrowed
view, and one non-generic default-`PASS` binding overridden by `child_t` loads
the child implementation from the dynamic type's vtable. Generic and deferred
bindings, class arrays, procedure-pointer calls, and other runtime `CLASS`
flows remain outside this slice and are rejected.

Unsupported features must fail during parsing, semantic analysis, or
lowering with a diagnostic. Silent partial lowering is a bug.

### Reduced scalar module-NAMELIST leaf (#628)

In a single source containing both units, a plain `use module` imports module
NAMELIST group metadata and fixed-length character scalar storage. A program
NAMELIST declaration with the same group name merges additional scalar
integer, real, logical, or fixed-length character members. This leaf covers
the pinned `namelist_use.f90` shape only: arrays, derived types, internal
character NAMELIST, separate `.fmod` metadata, and general NAMELIST writing
remain unsupported.

Generic specialization and cross-module inference wait for FortFront and
package-level orchestration contracts.

## Feature admission rule

A feature becomes supported only after all of these are true:

1. The FortFront API surface used by `ffc` is public and documented.
2. Any new runtime ABI is documented in `docs/RUNTIME_ABI.md`.
3. The direct LIRIC session lowerer implements the feature.
4. Behavioural tests cover success behaviour and relevant diagnostics.
5. The support contract, README, and development plan are updated in the same
   change.

## Cross-unit derived-type resolution (#337/#338)

A program that `use`s a separately compiled module may declare locals of
the imported derived type: `use M` (or `use M, only: T`) plus
`type(T) :: x` resolves `T` from `M.fmod` during declaration collection,
which imports the artefact before any declaration is resolved. A missing
`.fmod` at that stage stays tolerated and is reported by the executable
body walk as before. Module-wide imports are idempotent per module name;
renamed imports always run their collision validation, so repeating the
same rename is valid and two distinct renames under one local name are
rejected as ambiguous. A scalar `class(T)` dummy of a separately compiled
module subroutine receives the class descriptor, and `select type` and
type-bound subroutine dispatch in either unit see the actual's dynamic type,
because type identities are link-time values. A `class is` guard matches
only the extensions visible in the unit that holds the construct. Module functions with a
derived dummy are not exported to the `.fmod` yet, and default component
initialization of an imported type is not applied.

## `select type` on a class-pointer selector (#581 family)

`select type` over a `class(t)` POINTER selector resolves statically when
no extension of `t` is registered anywhere in the compilation - in-unit
arena or imported `.fmod`, both fully collected before lowering reaches
the selector. The dynamic-type set is then exactly {t} and the runtime
check is satisfied vacuously. An extension registered anywhere, or a
`class(*)` selector, keeps the runtime-descriptor path or the explicit
refusal; the child-instance dispatch (`show(k)` with `class(t)` dummy)
is byte-exact through the descriptor path either way.

## Formatted output: field width and zero-padding

A formatted `print` or `write` (to standard output, an external unit or a
scalar internal file) whose items are scalars, whole explicit-shape or
allocatable arrays, sections with constant bounds of explicit-shape arrays, or
implied-dos with constant bounds of these, interprets its format at run time
(see `docs/RUNTIME_ABI.md`, formatted transfer). The format may be a character
constant, a `FORMAT` statement label or a character variable, and
`advance='no'` keeps the record open. List-directed `write` to an external unit
or internal file takes the same path. A formatted or list-directed `read` from
standard input, an external unit or a scalar internal file into scalar
variables, elements of default integer and real arrays and the array forms
above is interpreted at run time too, with `IOSTAT=`, `IOMSG=`, `END=` and
`ERR=`. Statements with other array-valued items still expand a constant format
at compile time. Unformatted `read` and `write` on sequential and stream
units take the same item forms and are interpreted by the runtime with
gfortran's record layout. Other unformatted statements, for example with `REC=`
or `POS=`, are rejected with a diagnostic. Decimal and character fields on
that compile-time path lower to printf-shaped directives. Their minimum digits
and truncation use the printf precision field:

- `Iw.m` -> `%w.md`. `m` is the minimum digit count, zero-padded; `w` right-
  justifies the result. `m` is **not** cosmetic: `I5.3` of `42` is `"  042"`, and
  dropping `m` printed `"   42"`. `Iw.m` of `0` prints zeros, not blanks, while
  `m > 0`. `I0` and `Iw` without `m` keep plain `%d`/`%wd`.
- `Aw` -> `%w.Ns`. The precision truncates to `w`, the width pads. `(A3)` of
  `"ABCDEF"` is `"ABC"`; `(A5)` of `"AB"` is right-justified, matching gfortran,
  which is the padding direction this path already had and did not change.
- Integer `Bw[.m]`, `Ow[.m]`, and `Zw[.m]` on stdout `print` and `write`
  use radix 2, 8, and uppercase hexadecimal. They right-justify with blanks,
  add zeros only to satisfy an explicit minimum digit count, and emit
  width-many `*` if the digits do not fit. Width zero chooses the smallest
  field. A zero value with `.0` writes only blanks, including one blank with
  width zero. Integer kinds 1, 2, 4, and 8 preserve their storage bit pattern:
  `Z2` of `-1_1` is `FF`, `Z8` of `-1_4` is `FFFFFFFF`, and `Z4` of `-1_4`
  is `****`. A negative value is not inherently an overflow. Repeats, nested
  groups, and format reversion use the ordinary compound-format path.

### reshape in expression masks

`reshape(constant-list, constant-shape)` inside `any`/`all`/`count`
comparison masks folds to a literal mask side: Fortran fills reshape
column-major, which is linear storage order, so the reshaped constant
array is the literal's flat sequence with the new shape and the existing
literal-mask machinery compares it elementwise. Non-constant shapes and
`order=`/`pad=` keep today's refusal; arithmetic chains whose operand is
a reshape (`a + reshape(..) > reshape(..)`) and mask-of-masks
(`.. .and. ..` of two reshape comparisons) decline with
`not an identifier` (named refusals in
`tools/test_reshape_expr_parity.py`: runs=20 match=20 byte-exact,
`/var/tmp/ffc-goal/perf/rsx/report.tsv`, falsification recorded).
This closes the last gap in fortfront example
`io_implied_do_objects.f90`, now byte-exact end to end.

### Internal read: implied-do targets

`read (buf, fmt)` and `read (buf, *)` with a sole implied-do control
lower through a flattened target walk: loop variables bind per value,
nesting unfolds (`((a(i,j), i=1,2), j=1,2)`), and one sscanf per
statement carries one conversion per target with `%*[ ,]` separator
skips; format reversion needs no cursor because `%d` skips newlines.
Widths follow the existing single-value stance (`I0`/`Iw` -> `%[w]d`,
exact for single-space separation). Targets are i32 array elements;
A descriptors and implied-do beside other targets refuse by name.
Oracle `tools/test_internal_read_implied_do_parity.py`: runs=20
match=20 byte-exact vs gfortran (`/var/tmp/ffc-goal/perf/irido/report.tsv`),
falsification shown by removing separator skips (3 rows fail).

### Internal write: groups, repeats and implied-do

Formatted `print` with an implied-do now lowers through a flattened walk:
the value list expands with loop variables bound per value (multi-object
`(i, -i, i=2,1,-1)`, nested `((a(i,j), i=1,2), j=1,2)`, negative steps and
strides, constant bounds), and the format expands groups and repeat counts
into single-descriptor steps. Trailing `nX` steps are dropped because a
print record omits trailing blanks (F2018 13.10.2); this also holds for the
plain compound path with surplus trailing X. A zero-iteration control prints
the empty record. Array-constructor items stay a named gap
(`wide_multi` in `tools/test_print_implied_do_parity.py`,
`runs=21 match=21`, `/var/tmp/ffc-goal/perf/pimdo/report.tsv`).

`write (buf, fmt)` with a literal format expands the format at lowering time
into a flat list of single-use edit descriptors — `r(...)` groups and `rX`
repeats unrolled — and walks the value list once:

- Leading repeat counts route to the compound walker (`4I0`, `2(A,I2)`);
  previously `4I0` died in the single-descriptor parser.
- Implied-do controls with constant bounds and step expand at lowering time
  with the loop variable bound per iteration; objects may be expressions over
  the loop variable, multiple (`(i, -i, i=2,1,-1)`) or nested
  (`((a(i,j), i=1,2), j=1,2)`). Non-constant bounds and steps are refused
  with a diagnostic naming the implied-do.
- Format reversion writes a record-separating newline between records
  (F2018 13.10.2.1) and restarts the descriptor list.
- Expansion caps are explicit: at most 256 flattened descriptors and 64
  emitted values; exceeding either is a refusal, never silent truncation.

The surface is pinned by `tools/test_internal_write_implied_do_parity.py`
against gfortran (`runs=21 match=21`, per-row md5 in
`/var/tmp/ffc-goal/perf/iwido/report.tsv`). One named gap remains:
`rev_records` — a lone data descriptor with surplus values (`'(I0)' 1, 2`)
still dies in the pre-routing single-value guard.

Parity is machine-checked by `tools/test_format_edit_descriptor_parity.py`,
including default and narrow/wide integer kinds, negative patterns, overflow,
zero fields, minimum digits, repeats, and stdout `write`. The report records
full reference and ffc output MD5 digests and rejects failed compilations or
executions. `--work-dir` selects its scratch directory. Both the printf mappings
and the BOZ runtime conversion must preserve these byte comparisons.

## List-directed output of logical values

A comparison or logical infix written as a bare `print *`/`write(*,*)` item prints
`T` or `F` and is a supported item kind: `print *, 1<2` is `T`, `print *, 3>4` is
`F`, and logical operators mix freely with arithmetic and strings in the same
statement (`print *, 1<2, 3+4, "x"` is ` T       5 x`).

The item carries three independently-required behaviours, and a route that supplies
only some of them is a defect rather than a fix:

- the **node** must reach `lower_logical_expression` (it is not arithmetic);
- the **value** must be printed through `lower_print_logical_value`, not the
  integer descriptor - routing the value without the printer prints `1` and `0`
  where `T`/`F` is required, which is worse than the refusal it replaced;
- **intrinsic and user-overloaded** operators are separate routes. The overloaded
  branch already printed logical results; the intrinsic branch was the missing one
  (#761), and a fix at the binary-operator site does not cover unary `.not.`,
  which stays open on #761 with the same proof shape (`print "(L1)", .not.(1>2)`
  prints `T`).

Symbolic operators are covered. Dotted relational operators (`.lt.`, `.ge.`) are
**not** - they print the left operand as a real (`print *, 1.lt.2` gives
`   1.00000000`, not ` T`) because a real literal may end in a decimal point; that
is a tokenisation defect upstream of this contract, recorded as #763, and it is a
wrong answer rather than a refusal.

`tools/test_logical_print_parity.py` machine-checks this: `runs=36 match=34
refused=0 mismatch=0` with four `KNOWN_GAP` rows named in the report
(`/var/tmp/ffc-goal/perf/logprint/report.tsv`), falsification demonstrated. A
change to any of the three behaviours above must keep that oracle green.

## Descriptor TRANSFER sources

`TRANSFER` accepts a whole rank-one assumed-shape, automatic, or allocated source
with `integer(4)`/`real(4)` or `integer(8)`/`real(8)` elements. Element loads use
the shared descriptor path, preserving shifted bounds and supported positive
or negative byte strides. A scalar mold yields the leading element's bits.
A fixed rank-one array target accepts a constant `SIZE` equal to its extent;
without `SIZE`, an array mold is required and the live source extent must equal
the target extent. The mold kind must match the target kind in this slice.
The complete source prefix is evaluated before target stores, so an overlapping
or reversed source retains the value it had before assignment.

A live extent check diagnoses an empty source for a scalar result, an
insufficient source for explicit `SIZE`, or a mismatched array extent without
`SIZE`. FFC does not synthesize an unspecified result tail when source storage
is insufficient. Runtime targets, higher-rank runtime sources, empty array
targets, nonconstant `SIZE`, and character or unequal-size reinterpretation
remain outside this slice. Existing integer(8) runtime-section actual and
contained-procedure printing limitations remain separate from TRANSFER.
The independent oracle is `test_session_transfer_descriptor_compiler`: gfortran
output, 20 executions per program, and executable/output MD5 evidence.
