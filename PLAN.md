# FFC compiler goals

Updated 2026-12-04. This is the compiler delivery plan; issues specify observable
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
root cause. Each entry's `reason=` carries ffc's diagnostic. The suite is at
100% when every evaluated program passes (4319 owned XFAIL/FAIL today) and,
for the strict rate, every SKIP has been turned into an evaluated program
(3084 today).

The full suite is never run again. Progress comes from per-issue subset runs,
and the manifests are the running record.

### Backlog

Work top-down. Within a tier, larger groups go first.

**Tier 0: loop and merge path.** Everything below waits on these.

1. Green `main` in ffc and FortFront, so the merge queue can land work.
   ffc's Linux CI fails to link: `session_program_lowering_derived_type_ops`
   references `lower_i32_assigned_value`, defined in
   `session_program_lowering.f90`, which is undefined on Linux and resolves
   on macOS. FortFront's `test_issue_2455_argument_syntax_roundtrip` fails
   on `main` since 3 December.
2. Subset runs in seconds. A one-file `conformance_check.sh --files-from`
   run takes 84 s, while walking the file takes 1 s.
   `build_module_index` in `scripts/lib_conformance.sh` spawns about six
   processes for each of the 4280 LFortran files and takes 43 s. It runs
   once in the parent and once in each shard. Build the index in one `awk`
   pass, or cache it keyed by the corpus pin, and cap `--jobs` at the number
   of selected files. Target: a 10-file subset in under 15 s, compared with
   134 s today.
3. Owner selection: `--owner ORG/REPO#N [--reason TEXT]` picks the files of
   one issue, or of one diagnostic cluster in it, from the manifests.
4. Regression guard without a full run: every PR runs
   `--sample 200 --require-pass-only --seed <PR number>` on top of the
   changed issue's subset. Rotating seeds cover all 3716 PASS files in about
   19 PRs.
5. Dashboard from manifests. `refresh_conformance_metadata.py` already
   rewrites only the files in a report, so a PR commits its subset report's
   promotions. Generate `docs/PARITY_STATUS.md` counts from the manifests
   instead of from a full epoch, and drop the rule that the report revision
   must be an ancestor of `main`.

**Tier 1: wrong behaviour.**
#934 (23 regressions, all 10 LFortran files still fail on 4 December),
lazy-fortran/fortfront#3083 (93 invalid programs accepted),
#955 (375 wrong results or crashes), #936 (2 hangs), #935 (2 `coshf`
roundings).

**Tier 2: frontend and robustness.**
lazy-fortran/fortfront#3084 (188 false semantic errors),
lazy-fortran/fortfront#3085 (171 parse errors), #947 (172 identifier
queries on expressions), #953 (31 silent or backend failures),
lazy-fortran/fortfront#2951 (29 regressed valid files).

**Tier 3: lowering gaps.**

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

**Tier 4: SKIP to evaluated.** Each row needs a harness oracle and an issue.

| SKIP reason | Files | Oracle to add |
| --- | ---: | --- |
| unmodeled `dg-options` semantics | 1736 | ffc accepts the flag set, as no-op or implemented (`-std=`, `-fdefault-*`, ...) |
| no PROGRAM or BLOCK DATA root | 428 | `ffc -c` succeeds where `gfortran -c` succeeds |
| ffc and gfortran both reject | 333 | negative oracle: ffc must diagnose |
| unmodeled DejaGNU directives | 281 | per directive (`dg-error`, `dg-warning`, `dg-shouldfail`, ...) |
| `dg-additional-sources` | 74 | multi-file compilation |
| coarray | 202 | multi-image runtime, #799-#802 |
| OpenMP, OpenACC, GPU, vendor, legacy | 15 | stay out of scope as explicit extensions |

**Tier 5: language outside the corpora.** Fortran 2023 additions
(#767-#797), ENTRY (#456), Lazy specialization (#437, #433), and the
concrete bugs #628, #669, #671, #673, #751, #762, #765, #766.

### Iteration loop

One PR per diagnostic cluster, usually 5-50 programs:

1. Select the cluster with `--owner #N --reason TEXT` and reduce one program
   to a test case.
2. Edit, `fo build`, then `fo test <case>` (2 s warm).
3. Rerun the cluster subset, then the sample guard.
4. Commit code, test case and the refreshed manifest rows together. Open
   the PR ready for review and run `gh pr merge --squash --auto`. Do not
   wait for the queue; start the next cluster.

A defect in FortFront or LIRIC is fixed there, checked against the sibling
checkout with the same subset, and merged first. ffc builds against
FortFront `main` by path and LIRIC `main` by `LIBRARY_PATH`, so no pin needs
raising. The ffc PR that commits the promoted manifest rows follows.
Corpora come from `scripts/fetch_corpora.sh`, which takes 30 s.

- **Timeout:** 60 s while #936 and the 11 s DATA expansion of
  `gfortran-dg/pr49540-1.f90` remain. Return to a short timeout after them
  (#478).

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

## Safety summaries (optional)

Safe Fortran is checked by FortFront and `fo` while gfortran, flang or ifx
build the code ([design](https://github.com/lazy-fortran/fortfront/blob/main/docs/architecture/SAFETY_ANALYSIS.md)).
FFC is not needed for it. With `--safety`, FFC reads `<module>.fsum` summaries
of used modules and writes them beside `.fmod` (#1001). Dropping run-time checks
that a summary proves unnecessary and a semantics of the safe subset on the IR
with a stated trusted base are later, optional stages (#1002).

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

