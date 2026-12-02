# FFC compiler goals

Updated 2026-10-07. This is the compiler delivery plan; issues specify observable
success. Apply [goals and architectural freedom](https://github.com/lazy-fortran/fo/blob/main/doc/GOAL_DRIVEN_DEVELOPMENT.md).
Choose the smallest adequate design and revise it when evidence requires.
Internal representations, module lists and phase/extraction recipes are open.
Existing accepted language and public API/ABI contracts remain authoritative.

## Destination

Compile, link and correctly execute all modern standard Fortran through
Fortran 2023, including valid interactions, separate compilation and every ISO
parallel facility. Diagnose invalid programs accurately. No silently wrong
result, crash or hang is acceptable merely because a feature is difficult.

The target includes Fortran 90/95/2003/2008/2018/2023: arrays and descriptors,
character, derived types/PDTs, polymorphism, procedures/generics, I/O, intrinsics,
interoperability and the standard parallel facilities. Coarrays, images,
synchronization, collectives, atomics, locks, events, teams and notifications
remain required. Today's supported subset and corpus size do not limit this goal.

Accepted Lazy Fortran modes are an additional target. Unaccepted Synthesis,
traits/generics and other proposals do not silently become standard obligations.
Vendor syntax, OpenMP/OpenACC and accelerator-specific behavior remain explicit
extensions; promised compatibility modes retain their own scope.

## Current delivery

State on 2 December 2026:

- **Iteration loop:** one edited lowering file, then `fo test <case>`, takes
  about 5 s with fo main. A repeated run takes about 2-5 s. The default loop
  never runs corpus walkers (`test_conformance_gauntlet_smoke`, parity
  dashboard, full FortFront corpus). They run only on request.
- **Gate:** named focused tests compared with gfortran (or the standard clause)
  on the development machine. Merge immediately with `gh pr merge --squash
  --admin`. GitHub runs one fast hosted job. There is no nightly suite.
- **Known failing case:** `test_session_integer8_array_reduction_compiler`
  (#911).

Next work per language family, from the 2 December probes:

| Family | Next confirmed gaps |
| --- | --- |
| Arrays | `matmul` in expressions, `maxloc(dim=)` rank 2, assumed rank, pointer array `allocate`, array expressions into unsized allocatables, compile time of `maxloc`/`minloc`/`where`/`count` over large constant shapes |
| Character and I/O | unformatted sequential and stream I/O, character `max`/`min`, reshape into rank-2 allocatables |
| Derived and OOP | `same_type_as`/`extends_type_of`, SELECT TYPE on `class(*)` real(8), PDT `len` parameters, array component initializers, SOURCE=/MOLD= expressions, deallocating temporaries with allocatable components |
| Procedures and modules | ENTRY (#456), array-valued results as actual arguments, constructor actual arguments, procedure-pointer components, host-associated `len=*` and runtime-sized dummies, procedures imported under USE renames |
| Intrinsics and IEEE | IEEE logical inquiries, IEEE_VALUE classes, IEEE_CLASS/COPY_SIGN/LOGB/RINT/REM, reductions with MASK= (#766), ERFC_SCALED, NORM2 |
| Control and declarations | DATA for COMMON arrays (#751), `exit` from named BLOCK, DO CONCURRENT masks, implicit CHARACTER length, real PARAMETER from intrinsic calls, `.F90` preprocessing |
| C interoperability | procedure-pointer calls through `c_f_procpointer` interfaces, integer(1)/(2) results, character array dummies of rank above 1 |
| ISO parallel | `lock_type`/`event_type`/`team_type`, image-selector STAT=, NOTIFY (#801), multi-image runtime (#800), collective error results (#802) |

Unfinished branches from 2 December (pushed, unbuilt or untested):
`alloc-source-expr`, `arrays-r1-print-loops`, `character-io-r1-unformatted`,
`wip/*-ffc`.

## Ownership and contracts

| Provider | Desired responsibility |
| --- | --- |
| FFC | Correct compiler commands, lowering/runtime/ABI and consumer output |
| FortFront | Correct source interpretation, semantics, public facts and diagnostics |
| LIRIC | Correct public session/backend behavior, verification and emitted artifacts |
| Fo/Fx | Fast, correct development execution, shared reuse and exact evidence |
| standard | Accepted language contracts and independently reviewable proposals |

These are ownership boundaries, not mandatory internal layouts. Repair an
observed defect in its owning provider and recheck the original consumer.
Do not add a permanent consumer workaround for a reproducible provider defect.

Read the relevant accepted contracts when a task affects them:
[support](docs/SUPPORT_CONTRACT.md), [runtime ABI](docs/RUNTIME_ABI.md),
[array ABI](docs/ARRAY_DESCRIPTOR_ABI.md),
[character ABI](docs/CHARACTER_DESCRIPTOR_ABI.md) and
[conformance evidence](docs/CONFORMANCE.md). Change a public contract deliberately
with compatible migration/versioning and producer-consumer evidence where needed.

## Remaining language goals

| Family | Observable outcome |
| --- | --- |
| Source, scope and declarations | Valid forms preserve identity; invalid neighbors get precise diagnostics |
| Control flow | All required branches, loops, ENTRY and returns execute with correct side effects |
| Arrays | Standard rank/bounds/shape/sections/constructors/assignment/inquiry preserve values and aliasing |
| Character and I/O | Length, ownership, formatting, units, status and messages obey the selected standard |
| Derived/PDT/polymorphic values | Construction, allocation, dispatch, assignment and finalization are correct |
| Procedures and generics | Arguments, optionality, pointers, bindings and separate modules retain their interfaces |
| Intrinsics and IEEE | Required kinds, ranks, special values, flags and numerical behavior are correct |
| C interoperability | Published interfaces, pointer views and data/calling representations interoperate |
| ISO parallel | Required image-local/multi-image behavior, communication and failure/status semantics work |
| Accepted Lazy modes | Accepted inference/specialization semantics are reproducible and separately verified |

Issues cover scoped pieces of these goals. A slice may declare current unsupported
neighbors, but cannot remove the family from the full standard destination.
Fortran 2023 additions are indexed in [F2023_DELTA.md](docs/F2023_DELTA.md);
that index supplements rather than replaces the full language audit.

## Verification and publication

Use a named independent positive/negative oracle for the changed behavior and
the exact integrated compiler/tool identities. A reference compiler is useful
where it implements the feature; otherwise use the standard clause and an
independent model/implementation. Processor-dependent results require their
specified contract rather than arbitrary byte equality.

The controller commits/pushes locally verified increments promptly. Workers
return evidence and never promote main. Do not wait for full corpus coverage or
GitHub CI while implementation remains available. Old failures are first
reproduced against current code; confirmed current regressions receive priority.

Every generation retains its own evidence. Finite remaining coverage continues
after the focused gate and obsolete work can be superseded. Interrupted cases
remain untested; a marker or compilation cache hit is not PASS.

Declare full completion only on a frozen version with complete language-family
and interaction evidence, truthful maintained/corpus/rejection/ABI/platform
results and no unexplained FAIL/XFAIL/XPASS/FLAKY/SKIP/NOREF/timeout/OOM within
the claimed scope. Classify external extensions and invalid harness cases
explicitly. Performance audits remain independent advisory work.

## Historical evidence

[The pre-revision plan](https://github.com/lazy-fortran/ffc/blob/c204ad27cf3944878f90c634a23172b8b99bc78d/PLAN.md)
retains prior measurements, failing names and earlier architecture assumptions.
Generated dashboards are observations of their pinned epochs, never competing
plans. Keep active issues/current evidence concise and update them when work moves.
