# FFC compiler goals

Updated 2026-12-03. This is the compiler delivery plan; issues specify observable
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

State on 3 December 2026, from the four-suite run on sCluster (gfortran 16.2
reference, 60 s timeout, [dashboard](docs/PARITY_STATUS.md)):

| Suite | Programs | PASS | Evaluated pass rate | Unexpected FAIL |
| --- | ---: | ---: | ---: | ---: |
| fortfront-f90 | 634 | 375 | 98.9% | 3 |
| fortfront-lf | 267 | 223 | 83.5% | 0 |
| lfortran | 4280 | 1489 | 39.6% | 36 |
| gfortran-dg | 5938 | 1629 | 44.9% | 116 |

Every expected failure and unexpected FAIL is owned in
`test/conformance/xfail_*.txt` and `fail_owners_*.txt` by the issue for its
root cause. Each entry's `reason=` carries ffc's diagnostic. Work in this
order; within a step, larger groups first:

1. **Regressions.** #934 (23 programs that passed in October), and
   lazy-fortran/fortfront#3083 (93 invalid programs accepted without a
   diagnostic).
2. **Wrong results.** #955 (377 programs that compile but print a different
   result or crash), #936 (two generated programs that loop), #935 (`coshf`
   rounding on older glibc).
3. **Frontend and compiler robustness.** lazy-fortran/fortfront#3085 (171
   syntax errors on valid code), lazy-fortran/fortfront#3084 (188 false
   semantic errors), #947 (172 identifier queries on expression nodes), #953
   (31 silent or backend failures).
4. **Lowering gaps.**

   | Issue | Area | Programs |
   | --- | --- | ---: |
   | #939 | whole-array expressions, rank-2+ reads, runtime-shaped arrays | 547 |
   | #940 | expression node and kind coverage | 338 |
   | #941 | ALLOCATE forms, allocatable components | 312 |
   | #942 | derived constructors, assignment, nested components | 285 |
   | #943 | runtime-length character | 269 |
   | #944 | unformatted, internal, namelist and positioning I/O | 234 |
   | #946 | constant expressions with intrinsic calls | 197 |
   | #948 | remaining intrinsics and argument forms | 153 |
   | #945 | types and variables from modules and host scopes | 139 |
   | #949 | calls to module, external and internal functions | 135 |
   | #950 | POINTER/TARGET arrays and pointer assignment | 126 |
   | #952 | COMMON kinds, ENTRY, named EXIT, saved locals | 58 |
   | #951 | CLASS objects and SELECT TYPE | 55 |
   | #954 | single-construct long tail | 270 |

5. **Language outside the corpora.** Fortran 2023 additions (#767-#797),
   coarrays and the multi-image runtime (#799-#802), ENTRY (#456), Lazy
   specialization (#437, #433), and the concrete bugs #628, #669, #671,
   #673, #751, #762, #765, #766.

Loop and gate:

- **Iteration loop:** one edited lowering file, then `fo test <case>`, takes
  about 5 s. Corpus walkers (`test_conformance_gauntlet_smoke`, parity
  dashboard, full FortFront corpus) run only on request.
- **Gate:** named focused tests compared with gfortran (or the standard
  clause) on the development machine. Merge immediately with `gh pr merge
  --squash --admin`. GitHub runs one fast hosted job. There is no nightly.
- **Full runs:** on sCluster with `~/code/lazy-fortran-run/run-conformance.sbatch`
  (48 CPUs, about 30 min) at a commit on `main`, never at a branch: the
  dashboard requires the report's ffc revision to be an ancestor of `main`,
  and squash merges break that for branch commits. Regenerate the manifests
  with `scripts/refresh_conformance_metadata.py`, owners by root cause.
- **Timeout:** 60 s while #936 and the 11 s DATA expansion of
  `gfortran-dg/pr49540-1.f90` remain. Return to a short timeout after them
  (#478).

Unfinished branch: `arrays-r1-print-loops` (pushed, untested).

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
