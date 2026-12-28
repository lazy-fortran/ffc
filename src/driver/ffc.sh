#!/bin/sh
# Starts the compiler with a folder for its passing files. Under the name of a C or C++ compiler it only links the programs with
# object files of ffc, because these carry their source, and leaves everything else to that compiler.
FFC_HOME=$(dirname "$(readlink -f "$0")")
PATH=$(printf %s ":$PATH:" | sed "s|:$FFC_HOME/bin/*:|:|g; s|^:*||; s|:*\$||")
name=${0##*/}
case $name in
  cc | gcc | c++ | g++)
    kind=
    for a in "$@"; do
      case $a in
        -c | -S | -E | -M | -MM | -fsyntax-only | -r | *.c | *.cc | *.cpp | *.cxx | *.C) kind=other; break ;;
        *.o | *.a | *.so | @*) kind=link ;;
      esac
    done
    [ "$kind" = link ] || exec "$name" "$@"
    FFC_LINKER=$name
    export FFC_LINKER ;;
esac
FFC_WORK=$(mktemp -d "${TMPDIR:-/tmp}/ffc.XXXXXX") || exit 1
export FFC_HOME FFC_WORK PATH
trap 'rm -rf "$FFC_WORK"' EXIT
trap 'exit 1' HUP INT TERM
"$FFC_HOME/driver" "$@"
