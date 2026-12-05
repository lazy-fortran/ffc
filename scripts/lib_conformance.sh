#!/usr/bin/env bash
# lib_conformance.sh: shared helpers for the conformance gauntlet.
# Source this file; do not execute it directly.
#
# Public functions:
#   find_ffc               resolve ffc binary path
#   compile_with_ffc       compile a source file through ffc
#   compile_object_with_ffc  compile a source file through ffc -c
#   compile_with_gfortran  compile a source file with gfortran -w
#   run_capture            run an executable with timeout, capture stdout+stderr
#   compare_outputs        compare stdout files and exit statuses
#   ffc_source_sha256      hash compiler source inputs deterministically
#   parity_manifest_sha256 hash dashboard input manifests deterministically
#   build_module_index     map sibling module/submodule names to their files
#   resolve_prerequisites  order the sibling files a source needs compiled first

set -uo pipefail

CONFORMANCE_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ffc_source_sha256() {
    python3 "$CONFORMANCE_LIB_DIR/conformance_source_hash.py" "$1"
}

ffc_revision_source_sha256() {
    python3 "$CONFORMANCE_LIB_DIR/conformance_source_hash.py" "$1" \
        --revision "$2"
}

parity_manifest_sha256() {
    local root="$1"
    (
        cd "$root" || exit 1
        find . -maxdepth 1 -type f \( \
            -name 'xfail_*.txt' -o -name 'skip_*.txt' -o \
            -name 'fail_owners_*.txt' -o -name 'scopes_*.txt' -o \
            -name 'noref_*.txt' -o \
            -name 'owner_subsystems.txt' \) -print | LC_ALL=C sort | \
            while IFS= read -r path; do
                printf '%s\0' "$path"
                sha256sum "$path" | cut -d ' ' -f 1
            done
    ) | sha256sum | cut -d ' ' -f 1
}

parity_scope_count() {
    local root="$1"
    awk '!/^[[:space:]]*(#|$)/ { count++ } END { print count + 0 }' \
        "$root"/scopes_*.txt
}

require_clean_git_tree() {
    local root="$1" label="$2"
    shift 2
    local status
    status=$(git -C "$root" status --porcelain --untracked-files=all -- "$@") || {
        printf 'ERROR: cannot inspect %s Git tree\n' "$label" >&2
        return 1
    }
    if [ -n "$status" ]; then
        printf 'ERROR: dirty %s Git tree\n' "$label" >&2
        return 1
    fi
}

git_tree_revision() {
    git -C "$1" rev-parse 'HEAD^{tree}' 2>/dev/null
}

require_compiler_inputs_older_than_binary() {
    local binary="$1" project="$2" fortfront="$3" liric="$4"
    local root path label
    local -a paths
    while IFS=$'\t' read -r root label; do
        case "$label" in
            ffc) paths=(src app fpm.toml) ;;
            FortFront) paths=(src fpm.toml) ;;
            LIRIC) paths=(src include CMakeLists.txt) ;;
        esac
        while IFS= read -r -d '' path; do
            if [ "$root/$path" -nt "$binary" ]; then
                printf 'ERROR: compiler binary predates %s input: %s\n' \
                    "$label" "$path" >&2
                return 1
            fi
        done < <(git -C "$root" ls-files -z -- "${paths[@]}")
    done < <(printf '%s\t%s\n' "$project" ffc "$fortfront" FortFront \
        "$liric" LIRIC)
}

resolve_primary_checkout_root() {
    local fallback="$1"
    local common_dir
    local top

    common_dir=$(git -C "$fallback" rev-parse --path-format=absolute \
        --git-common-dir 2>/dev/null) || {
        cd "$fallback" && pwd
        return
    }

    if [ "$(basename "$common_dir")" = ".git" ]; then
        dirname "$common_dir"
        return
    fi

    top=$(git -C "$fallback" rev-parse --path-format=absolute \
        --show-toplevel 2>/dev/null) || true
    if [ -n "$top" ]; then
        echo "$top"
    else
        cd "$fallback" && pwd
    fi
}

# Resolve the ffc binary. Priority: --ffc arg > FFC_BIN env > own build/ tree.
#
# The binary must come from the checkout that owns this script. Resolving it by
# a relative path, or from PATH, lets a concurrently building sibling worktree
# supply the compiler: the suite then silently measures someone else's code and
# reports the result as this checkout's. Any candidate outside PROJECT_DIR/build
# is therefore rejected rather than used, and the emitted path is absolute.
find_ffc() {
    local project_dir build_dir candidate resolved path
    if [ -n "${FFC_BIN:-}" ]; then
        resolved=$(readlink -f "$FFC_BIN" 2>/dev/null) || resolved=""
        if [ -z "$resolved" ] || [ ! -x "$resolved" ]; then
            echo "ERROR: FFC_BIN is not an executable file: $FFC_BIN" >&2
            return 1
        fi
        echo "$resolved"
        return 0
    fi
    if [ -z "${PROJECT_DIR:-}" ]; then
        echo "ERROR: PROJECT_DIR is unset; cannot resolve ffc from own build tree." >&2
        return 1
    fi
    project_dir=$(readlink -f "$PROJECT_DIR" 2>/dev/null) || project_dir=""
    if [ -z "$project_dir" ]; then
        echo "ERROR: PROJECT_DIR does not exist: $PROJECT_DIR" >&2
        return 1
    fi
    build_dir="$project_dir/build"
    # Pick the most recently built ffc. Several may coexist (build/fo/bin/ffc
    # from the fo backend, build/gfortran_*/app/ffc from fpm); an arbitrary
    # head -1 can return a stale one whose lowering predates recent fixes.
    candidate=""
    while IFS= read -r -d '' path; do
        [ -x "$path" ] || continue
        if [ -z "$candidate" ] || [ "$path" -nt "$candidate" ]; then
            candidate="$path"
        fi
    done < <(find "$build_dir" -name ffc -type f -print0 2>/dev/null)
    if [ -n "$candidate" ]; then
        resolved=$(readlink -f "$candidate" 2>/dev/null) || resolved=""
        case "$resolved" in
            "$build_dir"/*)
                echo "$resolved"
                return 0 ;;
            *)
                echo "ERROR: ffc candidate escapes own build tree: $candidate" >&2
                return 1 ;;
        esac
    fi
    echo "ERROR: no ffc binary in $build_dir. Run 'fo build' first." >&2
    return 1
}

# The corpus test and runner share this membership contract. Listing never
# resolves a compiler or consumes manifests, and includes LF's .f90 fixtures.
conformance_suite_files() {
    local suite="$1" root="$2"
    case "$suite" in
        fortfront-lf)
            find "$root" -maxdepth 1 -type f \
                \( -name '*.lf' -o -name '*.f90' \) -print ;;
        fortfront-f90|lfortran|gfortran-dg)
            find "$root" -maxdepth 1 -type f -name '*.f90' -print ;;
        *) printf 'ERROR: unknown conformance suite: %s\n' "$suite" >&2
            return 1 ;;
    esac | LC_ALL=C sort
}

# conformance_run_measured <label> <diagnostic_file> <command> [args...]
# Run one compiler command while appending a stable timing/RSS record and its
# diagnostics to the current case files. Outside the gauntlet the globals are
# unset, so callers retain the historical quiet behavior.
conformance_run_measured() {
    local label="$1" diagnostic_file="$2"
    local metrics_file="${CONFORMANCE_METRICS_FILE:-}" status
    local action_timeout metadata runner scratch_cwd
    local -a metric_args=()
    shift 2
    [ -n "$diagnostic_file" ] || diagnostic_file=/dev/null
    CONFORMANCE_ACTION_TERMINATION="exec-error"
    CONFORMANCE_ACTION_SIGNAL=0
    runner="$CONFORMANCE_LIB_DIR/conformance_action.py"
    if [ "${1:-}" = timeout ] && [ "$#" -ge 3 ]; then
        action_timeout="$2"
        shift 2
    else
        action_timeout=86400
    fi
    metadata=$(mktemp "${TMPDIR:-/tmp}/ffc-action-XXXXXX") || return 126
    # An empty working directory: compilers search it for module files, so a
    # stray m.mod in the caller's directory must not shadow the case's own.
    scratch_cwd=$(mktemp -d "${TMPDIR:-/tmp}/ffc-action-cwd-XXXXXX") || {
        rm -f "$metadata"
        return 126
    }
    if [ -n "$metrics_file" ]; then
        metric_args=(--metrics "$metrics_file" --metric-label "$label")
    fi
    if python3 "$runner" --cwd "$scratch_cwd" --timeout "$action_timeout" \
            --output "$diagnostic_file" --metadata "$metadata" \
            ${metric_args[@]+"${metric_args[@]}"} --append -- "$@"; then
        status=0
    else
        status=$?
    fi
    if [ -s "$metadata" ]; then
        IFS=$'\t' read -r status CONFORMANCE_ACTION_TERMINATION \
            CONFORMANCE_ACTION_SIGNAL < "$metadata"
    fi
    rm -f "$metadata"
    rm -rf "$scratch_cwd"
    return "$status"
}

# compile_with_ffc <source> <exe> <ffc_path> [extra_args...]
# Returns 0 on success, non-zero on failure. Extra arguments (e.g. -I dir and
# prerequisite .o files for separate compilation) are passed straight to ffc.
compile_with_ffc() {
    local source="$1" exe="$2" ffc="$3"
    shift 3
    conformance_run_measured ffc_compile \
        "${FFC_COMPILER_DIAGNOSTIC_FILE:-}" \
        timeout "${FFC_COMPILE_TIMEOUT:-10}" "$ffc" "$source" -o "$exe" "$@"
}

# modules_defined_in <source>
# Emit the lowercase names of modules DEFINED in the file, one per line.
# Matches a bare `module <name>` definition line; excludes `module procedure`
# and `submodule(...)`.
modules_defined_in() {
    local source="$1"
    grep -iE '^[[:space:]]*module[[:space:]]+[a-zA-Z][a-zA-Z0-9_]*[[:space:]]*$' \
        "$source" 2>/dev/null \
        | sed -E 's/^[[:space:]]*[mM][oO][dD][uU][lL][eE][[:space:]]+//' \
        | sed -E 's/[[:space:]]*$//' \
        | tr 'A-Z' 'a-z'
}

# submodule_parents_in <source>
# Emit the lowercase parent-module names for any `submodule(parent) name` units
# in the file. The leftmost identifier in the parenthesised ancestor list is the
# module whose interfaces the submodule implements.
submodule_parents_in() {
    local source="$1"
    grep -iE '^[[:space:]]*submodule[[:space:]]*\([[:space:]]*[a-zA-Z]' \
        "$source" 2>/dev/null \
        | sed -E 's/^[[:space:]]*[sS][uU][bB][mM][oO][dD][uU][lL][eE][[:space:]]*\([[:space:]]*([a-zA-Z][a-zA-Z0-9_]*).*/\1/' \
        | tr 'A-Z' 'a-z'
}

# modules_used_in <source>
# Emit the lowercase names of modules USEd by the file, one per line.
modules_used_in() {
    local source="$1"
    grep -iE '^[[:space:]]*use[[:space:]]' "$source" 2>/dev/null \
        | sed -E 's/^[[:space:]]*[uU][sS][eE][[:space:]]+//' \
        | sed -E 's/^,[^:]*::[[:space:]]*//' \
        | sed -E 's/[[:space:]]*[,!].*$//' \
        | sed -E 's/[[:space:]]*$//' \
        | tr 'A-Z' 'a-z' \
        | awk 'NF'
}

# lfortran_run_map <CMakeLists.txt>
# Print name<TAB>labels<TAB>gfortran-args for every RUN(...) entry, which may
# span several lines. Text after '#' is a comment.
lfortran_run_map() {
    awk '
        /^[[:space:]]*RUN\(NAME / { entry = ""; collecting = 1 }
        collecting {
            line = $0
            sub(/#.*/, "", line)
            entry = entry " " line
        }
        collecting && /\)/ {
            collecting = 0
            gsub(/[()]/, " ", entry)
            n = split(entry, w, /[[:space:]]+/)
            name = ""; labels = ""; gargs = ""; mode = ""
            for (i = 1; i <= n; i++) {
                if (w[i] == "") continue
                if (w[i] ~ /^[A-Z][A-Z0-9_]+$/) { mode = w[i]; continue }
                if (mode == "NAME" && name == "") name = w[i]
                else if (mode == "LABELS") labels = labels (labels == "" ? "" : " ") w[i]
                else if (mode == "GFORTRAN_ARGS") gargs = gargs (gargs == "" ? "" : " ") w[i]
            }
            if (name != "") printf "%s\t%s\t%s\n", name, labels, gargs
        }' "$1"
}

# build_module_index <suite_dir> <index_file>
# Write a "mod\t<modname>\t<file>" line for every module defined by a sibling
# file in the suite directory, and a "sub\t<parent>\t<file>" line for every
# submodule unit. Matching is case-insensitive (names already lowercased).
build_module_index() {
    local dir="$1" index="$2"
    # One awk pass over all files: spawning grep/sed per file made this 43 s
    # for the 4280-file LFortran suite, paid by every subset run.
    find "$dir" -maxdepth 1 \( -name '*.f90' -o -name '*.lf' \) -type f \
        | LC_ALL=C sort \
        | tr '\n' '\0' \
        | LC_ALL=C xargs -0 awk '
            function flush() {
                if (nm) printf "%s", mods
                if (ns) printf "%s", subs
                mods = ""; subs = ""; nm = 0; ns = 0
            }
            FNR == 1 {
                flush()
                base = FILENAME
                sub(/.*\//, "", base)
            }
            {
                line = tolower($0)
                if (line ~ /^[[:space:]]*module[[:space:]]+[a-z][a-z0-9_]*[[:space:]]*$/) {
                    name = line
                    sub(/^[[:space:]]*module[[:space:]]+/, "", name)
                    sub(/[[:space:]]*$/, "", name)
                    mods = mods "mod\t" name "\t" base "\n"; nm = 1
                } else if (line ~ /^[[:space:]]*submodule[[:space:]]*\([[:space:]]*[a-z]/) {
                    name = line
                    sub(/^[[:space:]]*submodule[[:space:]]*\([[:space:]]*/, "", name)
                    match(name, /^[a-z][a-z0-9_]*/)
                    name = substr(name, 1, RLENGTH)
                    subs = subs "sub\t" name "\t" base "\n"; ns = 1
                }
            }
            END { flush() }' > "$index"
}

# index_file_for_module <index> <modname>
# Echo the first sibling file basename that DEFINES the given module.
index_file_for_module() {
    local index="$1" modname="$2"
    awk -F'\t' -v m="$modname" '$1=="mod" && $2==m {print $3; exit}' "$index"
}

# index_submodule_files <index> <modname>
# Echo all sibling file basenames whose submodules name the given parent module.
index_submodule_files() {
    local index="$1" modname="$2"
    awk -F'\t' -v m="$modname" '$1=="sub" && $2==m {print $3}' "$index"
}

# resolve_prerequisites <source> <suite_dir> <index> <out_list>
# Resolve, in dependency order, the sibling files that must be compiled before
# <source> so the modules it USEs are available. A module is a prerequisite only
# when it is not defined in <source> itself and a sibling file defines it.
# Module-to-module dependencies are followed transitively. Submodule files that
# implement a pulled-in module's interfaces are appended so the final link
# resolves their procedures. Writes one path per line, in compile order
# (dependencies first); the list is empty when <source> is self-contained.
resolve_prerequisites() {
    local source="$1" dir="$2" index="$3" out="$4"
    : > "$out"
    local seen_files="" pulled_mods=""
    _rp_collect() {
        local f="$1"
        local self_mods u dep
        self_mods=$(modules_defined_in "$f")
        while IFS= read -r u; do
            [ -z "$u" ] && continue
            if printf '%s\n' "$self_mods" | grep -Fxq -- "$u"; then
                continue
            fi
            dep=$(index_file_for_module "$index" "$u")
            [ -z "$dep" ] && continue
            [ "$dep" = "$(basename "$f")" ] && continue
            case " $pulled_mods " in *" $u "*) ;; *) pulled_mods="$pulled_mods $u" ;; esac
            case " $seen_files " in
                *" $dep "*) ;;
                *)
                    seen_files="$seen_files $dep"
                    _rp_collect "$dir/$dep"
                    printf '%s/%s\n' "$dir" "$dep" >> "$out"
                    ;;
            esac
        done < <(modules_used_in "$f")
    }
    _rp_collect "$source"
    # Append submodule implementation files for every pulled-in module. A
    # submodule may declare further child modules, so iterate to a fixpoint.
    local changed=1 m sf nm newmods
    while [ "$changed" -eq 1 ]; do
        changed=0
        for m in $pulled_mods; do
            while IFS= read -r sf; do
                [ -z "$sf" ] && continue
                case " $seen_files " in
                    *" $sf "*) continue ;;
                esac
                seen_files="$seen_files $sf"
                printf '%s/%s\n' "$dir" "$sf" >> "$out"
                newmods=$(modules_defined_in "$dir/$sf")
                while IFS= read -r nm; do
                    [ -z "$nm" ] && continue
                    case " $pulled_mods " in *" $nm "*) ;; *) pulled_mods="$pulled_mods $nm"; changed=1 ;; esac
                done <<< "$newmods"
            done < <(index_submodule_files "$index" "$m")
        done
    done
    unset -f _rp_collect
}

# resolve_extra_sources <source> <manifest>
# Emit explicit sibling sources required by a corpus harness's EXTRAFILES
# contract. USE-based module dependencies remain handled by the index above.
resolve_extra_sources() {
    local source="$1" manifest="$2"
    [ -f "$manifest" ] || return 0
    awk -v source="$source" '
        /^[[:space:]]*#/ || NF == 0 { next }
        $1 == source { for (i = 2; i <= NF; i++) print $i }
    ' "$manifest"
}

# compile_object_with_ffc <source> <object> <ffc_path>
# Returns 0 on success, non-zero on failure.
compile_object_with_ffc() {
    local source="$1" object="$2" ffc="$3"
    conformance_run_measured ffc_compile \
        "${FFC_COMPILER_DIAGNOSTIC_FILE:-}" \
        timeout "${FFC_COMPILE_TIMEOUT:-10}" "$ffc" "$source" -c -o "$object"
}

# compile_object_with_ffc_inc <source> <object> <ffc_path> <inc_dir>
# Compile a prerequisite module/submodule file to an object, with <inc_dir> on
# the include path so it can USE earlier prerequisites' .fmod files. ffc writes
# each module's .fmod next to the object, so passing -o inside <inc_dir> places
# the .fmod where the main file's -I search later finds it.
compile_object_with_ffc_inc() {
    local source="$1" object="$2" ffc="$3" inc_dir="$4"
    conformance_run_measured ffc_compile \
        "${FFC_COMPILER_DIAGNOSTIC_FILE:-}" \
        timeout "${FFC_COMPILE_TIMEOUT:-10}" \
        "$ffc" "$source" -c -o "$object" -I "$inc_dir"
}

# compile_object_with_extra_inc <source> <object> <ffc_path> <inc_dir>
# Compile an explicit corpus companion with the compiler matching its source
# language. C/C++ companions are linked into an ffc-built Fortran executable;
# Fortran companions still go through ffc so their module files and ABI match.
compile_object_with_extra_inc() {
    local source="$1" object="$2" ffc="$3" inc_dir="$4"
    local extension compiler
    extension="${source##*.}"
    case "$extension" in
        c)
            compiler="${CC:-cc}"
            conformance_run_measured dependency_compile \
                "${FFC_COMPILER_DIAGNOSTIC_FILE:-}" \
                timeout "${C_COMPILE_TIMEOUT:-${FFC_COMPILE_TIMEOUT:-10}}" \
                "$compiler" -I "$inc_dir" -c "$source" -o "$object"
            ;;
        C|cc|CC|cpp|CPP|cxx|CXX)
            compiler="${CXX:-c++}"
            conformance_run_measured dependency_compile \
                "${FFC_COMPILER_DIAGNOSTIC_FILE:-}" \
                timeout "${CXX_COMPILE_TIMEOUT:-${FFC_COMPILE_TIMEOUT:-10}}" \
                "$compiler" -I "$inc_dir" -c "$source" -o "$object"
            ;;
        *)
            extension="${extension,,}"
            case "$extension" in
                f|f03|f08|f77|f90|f95|f18|for|lf)
                    compile_object_with_ffc_inc "$source" "$object" "$ffc" \
                        "$inc_dir"
                    return $?
                    ;;
                *)
                    echo "unsupported companion source extension: $source" >&2
                    return 2
                    ;;
            esac
            ;;
    esac
}

# compile_with_gfortran <source> <exe> [extra_sources...]
# Returns 0 on success, non-zero on failure. Extra source files (prerequisite
# module/submodule files for separate compilation) are compiled together with
# <source>; they are placed BEFORE the main source on the command line so the
# program's USE statements see freshly emitted .mod files. Each call writes its
# .mod files into a private temp directory so concurrent or sequential tests
# cannot collide on a shared module-output directory.
compile_with_gfortran() {
    local source="$1" exe="$2"
    shift 2
    local mod_dir status
    mod_dir=$(mktemp -d "${TMPDIR:-/tmp}/ffc_gfmod_XXXXXX") || return 1
    conformance_run_measured ref_compile \
        "${REF_COMPILER_DIAGNOSTIC_FILE:-}" \
        timeout "${GFORTRAN_COMPILE_TIMEOUT:-${FFC_COMPILE_TIMEOUT:-10}}" \
        gfortran -w -J "$mod_dir" "$@" "$source" -o "$exe"
    status=$?
    rm -rf "$mod_dir"
    return $status
}

# run_capture <exe> <out_file> <timeout_seconds> [metric_label] [stdin_file]
# Runs the executable, captures stdout+stderr to out_file, respects timeout.
# Returns the exit status of the executable (or 124 if timed out).
# stdin is redirected from /dev/null: the caller drives the file list on the
# loop's stdin, and a test program that reads stdin (PAUSE, READ) must not steal
# those lines and corrupt later iterations.
run_capture() {
    local exe="$1" out_file="$2" timeout="$3"
    local metric_label="${4:-run}" metrics_file="${CONFORMANCE_METRICS_FILE:-}"
    local stdin_file="${5:-/dev/null}"
    local sandbox status metadata runner
    local -a metric_args=()
    RUN_CAPTURE_TERMINATION="exec-error"
    RUN_CAPTURE_SIGNAL=0
    runner="$CONFORMANCE_LIB_DIR/conformance_action.py"
    # Run from a scratch directory, not the caller's cwd. A corpus program that
    # opens a file by bare name (lfortran integration_tests/file_08.f90 writes
    # 'file_08.txt') otherwise litters whatever directory drove the gauntlet,
    # which is the ffc repository root.
    sandbox=$(mktemp -d "${TMPDIR:-/tmp}/ffc-run-XXXXXX") || return 126
    metadata="$sandbox/action.tsv"
    if [ -n "$metrics_file" ]; then
        metric_args=(--metrics "$metrics_file" --metric-label "$metric_label")
    fi
    python3 "$runner" --cwd "$sandbox" --timeout "$timeout" \
        --output "$out_file" --metadata "$metadata" \
        ${metric_args[@]+"${metric_args[@]}"} --stdin "$stdin_file" -- "$exe"
    status=$?
    if [ -s "$metadata" ]; then
        IFS=$'\t' read -r status RUN_CAPTURE_TERMINATION \
            RUN_CAPTURE_SIGNAL < "$metadata"
    else
        RUN_CAPTURE_TERMINATION="exec-error"
        RUN_CAPTURE_SIGNAL=0
    fi
    rm -rf "$sandbox"
    return $status
}

# compare_outputs <ffc_out> <ref_out> <ffc_exit> <ref_exit>
# Returns 0 if both stdout and exit codes match, 1 otherwise.
compare_outputs() {
    local ffc_out="$1" ref_out="$2" ffc_exit="$3" ref_exit="$4"
    if [ "$ffc_exit" != "$ref_exit" ]; then
        return 1
    fi
    if diff -q "$ffc_out" "$ref_out" > /dev/null 2>&1; then
        return 0
    fi
    # Both stopped with the same error status. gfortran adds a source locator
    # and a backtrace with run-dependent addresses to its runtime error; they
    # are not part of the program's behaviour.
    [ "$ffc_exit" -ne 0 ] || return 1
    [ "$(runtime_error_text "$ffc_out")" = "$(runtime_error_text "$ref_out")" ]
}

# runtime_error_text <file>
# The output without gfortran's "At line N of file" locator, its backtrace
# and blank lines.
runtime_error_text() {
    # Frames read "#0  0x... in fn" on Linux and "#0  0x..." on macOS.
    grep -Ev '^At line [0-9]+ of file |^Error termination\. Backtrace:$|^#[0-9]+ +0x[0-9a-fA-F]+( in |$)|^[[:space:]]*$' \
        "$1"
}

# numeric_structure <file>
# Emit the file's output with every numeric literal collapsed to a single 'N'
# token and runs of whitespace collapsed to one space. Two outputs share a
# numeric structure when they differ only in the magnitude and field width of
# their numbers, which is the signature of a nondeterministic timing/random
# program.
numeric_structure() {
    local file="$1"
    sed -E 's/[+-]?[0-9]+\.?[0-9]*([eEdD][+-]?[0-9]+)?/N/g; s/[[:space:]]+/ /g; s/^ //; s/ $//' \
        "$file"
}

# reference_is_nondeterministic <exe> <timeout>
# True when two runs of the reference executable produce different stdout but a
# matching numeric structure. Such programs (CPU_TIME, SYSTEM_CLOCK, RANDOM_*)
# cannot be compared byte-for-byte; they are compared structurally instead.
reference_is_nondeterministic() {
    local exe="$1" timeout="$2"
    local a b sandbox
    # Same scratch-directory discipline as run_capture: these two probe runs
    # execute the corpus program twice and would litter the caller's cwd.
    sandbox=$(mktemp -d "${TMPDIR:-/tmp}/ffc-nd-XXXXXX") || return 1
    a=$( cd "$sandbox" && timeout "$timeout" "$exe" 2>&1 < /dev/null ) || {
        rm -rf "$sandbox"; return 1; }
    b=$( cd "$sandbox" && timeout "$timeout" "$exe" 2>&1 < /dev/null ) || {
        rm -rf "$sandbox"; return 1; }
    rm -rf "$sandbox"
    [ "$a" != "$b" ]
}

# compare_structural <ffc_out> <ref_out> <ffc_exit> <ref_exit>
# Like compare_outputs but ignores numeric magnitudes and field widths. Used
# only when the reference program is nondeterministic.
compare_structural() {
    local ffc_out="$1" ref_out="$2" ffc_exit="$3" ref_exit="$4"
    if [ "$ffc_exit" != "$ref_exit" ]; then
        return 1
    fi
    [ "$(numeric_structure "$ffc_out")" = "$(numeric_structure "$ref_out")" ]
}

# check_xfail <manifest_path> <suite_relative_path>
# Returns 0 if the path is listed in the xfail manifest, 1 otherwise.
check_xfail() {
    local manifest="$1" path="$2"
    if [ ! -f "$manifest" ]; then
        return 1
    fi
    local stripped
    stripped=$(echo "$path" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    grep -Fxq -- "$stripped" "$manifest"
}

# Escape a string for safe JSON embedding (handles backslash, quotes, newlines).
json_escape() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\r'/\\r}"
    s="${s//$'\t'/\\t}"
    printf '%s' "$s"
}
