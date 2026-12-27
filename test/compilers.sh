#!/bin/sh
# The compiler is ordinary Fortran: every compiler installed here accepts it without a warning. compilers.sh BUILD_DIRECTORY
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$1"/*.f90 "$work"
cd "$work"
check() {    # file, compiler and options: each with its own folder for the modules
    file=$1
    shift
    folder=$(mktemp -d "$work/XXXXXX")
    (cd "$folder" && "$@" -c "../$file" -o file.o) > "$folder/messages" 2>&1 || { cat "$folder/messages"; touch "$work/failed"; }
}
for file in *.f90; do
    for year in f2008 f2018 f2023; do
        check $file gfortran -std=$year -pedantic -Wall -Werror &
    done
    if command -v flang > /dev/null; then check $file flang -std=f2018 -pedantic -Werror & fi
    # external procedures without an interface are standard, LFortran wants an option for them
    if command -v lfortran > /dev/null; then check $file lfortran --no-style-suggestions --implicit-interface & fi
done
wait
test ! -e failed
echo $(ls *.f90) "accepted by gfortran as Fortran 2008, 2018 and 2023$(command -v flang > /dev/null && echo ", Flang")$(command -v lfortran > /dev/null && echo ", LFortran")"
