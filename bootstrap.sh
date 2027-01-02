#!/bin/sh
# ffc from the seed, without another compiler, into build/compiler. It needs a shell with the usual tools, and git unless the sources of the
# dependencies are here. On Linux PROCESSOR=aarch64 is for the other processor, in qemu-aarch64 and into build/compiler-aarch64. On macOS with
# ARM64 gfortran makes the starter, the program that starts all others.
#   sh bootstrap.sh              builds what has changed
#   sh bootstrap.sh hello.f90    then translates a program and runs it
#   sh bootstrap.sh f1           builds only F1, build/compiler/f1, for the repositories whose programs it translates
#   sh bootstrap.sh places       also writes build/compiler/places, the folders of the dependencies
#   sh bootstrap.sh quick        builds all but ffc by itself, which takes longest. The tests do so
set -eu
program=
case ${1:-} in '' | f1 | places | quick) ;; *) program=$(realpath "$1") ;; esac
cd "$(dirname "$0")"
machine=$(uname -m)
[ "$machine" != arm64 ] || machine=aarch64
processor=${PROCESSOR:-$machine}
system=$(uname -s)
case $processor in x86_64 | aarch64) ;; *) echo "no code for the processor $processor" >&2; exit 1 ;; esac
b=build/compiler
[ "$processor" = "$machine" ] || b=$b-$processor
mkdir -p $b
exec 9> $b/lock                                      # tests that start together build once
command -v flock > /dev/null && flock 9

# A dependency stands in a folder here, as in the archive of a release, where a variable such as FORTRT says, or where fo and fpm keep it
place_of() {
  given=$(eval echo "\${$(echo "$1" | tr a-z A-Z):-}")
  if [ -n "$given" ]; then echo "$given"; return; fi
  if [ -d "$1" ]; then echo "$1"; return; fi
  revision=$(sed -n "s/^$1 = .*rev = \"\([0-9a-f]*\)\".*/\1/p" fpm.toml)
  folder=build/dependencies/$1
  if [ "$(git -C "$folder" rev-parse HEAD 2> /dev/null)" != "$revision" ]; then
    mkdir -p "$folder"
    git -C "$folder" init -q
    git -C "$folder" fetch -q --depth 1 "https://github.com/lazy-fortran/$1" "$revision" >&2
    git -C "$folder" -c advice.detachedHead=false checkout -qf FETCH_HEAD >&2
  fi
  echo "$folder"
}
# Builds $b/RESULT with a function, unless the files behind it are as they were. The function writes to the name it gets
build() {                                             # RESULT FUNCTION FILES
  result=$1 function=$2
  shift 2
  state=$({ grep "^$function() " bootstrap.sh; cat "$@"; } | cksum)
  [ -e "$b/$result" ] && [ "$(cat "$b/$result.state" 2> /dev/null)" = "$state" ] && return
  rm -f "$b/$result"
  $function "$b/$result.new" "$@"
  mv "$b/$result.new" "$b/$result"
  echo "$state" > "$b/$result.state"
}
fortseed=$(place_of fortseed)
make_starter() { mkdir -p $b/starter-files; gfortran -O2 -J $b/starter-files -o "$@"; }
if [ "$system" = Darwin ]; then
  build starter make_starter "$(place_of fortrt)/macos/fortrt_linux_calls.f90" macos/starter.f90
  export RUN="$PWD/$b/starter"
fi
sh "$fortseed/bootstrap.sh" $processor
seed=$fortseed/build/$processor
run=$(cat "$seed/run")

# In the text of a program its library has other names than fortrt, which can also be a part of the program
own_names() { sed 's/fortrt_/ffc_rt_/g' "$@"; }
# The text of a program: its file and behind each other the modules that it uses, each in front of those that use it. F1 has room for 4 MB,
# which the blanks at the start of the lines need not fill. One stays: a line that starts with a comment can begin another file
joined() {
  awk '
    function visit(file,   list, i, n) {
      if (file in done) return
      done[file] = 1
      n = split(uses[file], list, " ")
      for (i = 1; i <= n; i++) if (list[i] in home) visit(home[list[i]])
      print file
    }
    NR == 1 { first = FILENAME }
    /^ *module +[a-z]/ && $2 != "procedure" && $2 != "subroutine" && $2 != "function" { home[$2] = FILENAME }
    /^ *use +[a-z]/ { name = $2; sub(/,.*/, "", name); uses[FILENAME] = uses[FILENAME] " " name }
    END { visit(first) }' "$1" $b/wide_numbers.f90 $b/format_rules.f90 chain/workers.f90 \
    $(find src "$fortfront/src" "$fortback/src" -name '*.f90' ! -path 'src/host/*') | xargs cat | sed 's/^  */ /'
}
all_right() { for job in "$@"; do wait "$job" || exit 1; done; }

by_f0() { cat "$2" "$3" | $run "$seed/f0" > "$1.a2"; cat "$1.a2" "$fortseed/f0_runtime.a2" "$fortseed/runtime.a2" | $run "$seed/a2" > "$1"; }
by_f1() { $run $b/f1 < "$2" > "$1.a2"; cp "$1.a2" "${1%.new}.a2"; cat "$1.a2" chain/f1_runtime.a2 "$fortseed/runtime.a2" | $run "$seed/a2" > "$1"; }
by_ffc() { text "$2" "$3" | $run $b/fortran_to_a2 > "$1.a2"; cat $b/start.a2 "$1.a2" | $run "$seed/a2" > "$1"; mv "$1.a2" "${1%.new}.a2"; }
library() { text "$2" | $run $b/store_library > "$1"; }
# ffc, which F1 has built, builds itself. The result does so again and writes the same
by_itself() { by_ffc "$@"; text "$2" "$3" | $run "$1" | cmp - "${1%.new}.a2"; }

build f1 by_f0 "$fortseed/first_stage.f90" chain/f1.f90 "$seed/f0" "$seed/a2" "$fortseed/f0_runtime.a2" "$fortseed/runtime.a2"
if [ "${1:-}" = f1 ]; then
  [ -e $b/places ] || echo "export fortseed='$(realpath "$fortseed")' chain='$(realpath "$seed")'" > $b/places
  exit 0
fi

# What is not for x86-64 says so in its first line
[ "$processor" = x86_64 ] && header= || header="!\$fo language(2023) processor($processor)"
text() {                                              # a program for the translator. Its own first line can be about its language
  if [ -z "$header" ]; then cat "$@"; return; fi
  case $(head -n 1 "$1") in
    '!$fo'*) echo "$(head -n 1 "$1") processor($processor)"; sed 1d "$1"; shift ;;
    *) echo "$header" ;;
  esac
  cat "$@"
}
fortfront=$(place_of fortfront) fortrt=$(place_of fortrt) fortback=$(place_of fortback)
# Writes a file only if its content is new, since another test may be reading it
keep() { cat > "$1.new"; if cmp -s "$1.new" "$1"; then rm "$1.new"; else mv "$1.new" "$1"; fi; }
{
  for name in fortseed fortfront fortrt fortback; do eval "echo \"export $name='\$(realpath \"\$$name\")'\""; done
  echo "export build='$PWD/$b' chain='$(realpath "$seed")' run='$run' processor=$processor stored_library='$PWD/$b/library.$processor'"
  echo "header='$header'"
  sed -n '/^text() /,/^}/p' bootstrap.sh
} | keep $b/places
[ "${1:-}" != places ] || exit 0
sed 's/fortrt_wide_numbers/wide_numbers/' "$fortrt/src/fortrt_wide_numbers.f90" | keep $b/wide_numbers.f90
sed 's/fortrt_format_rules/format_rules/' "$fortrt/src/fortrt_format_rules.f90" | keep $b/format_rules.f90
for name in store_library fortran_to_a2 describe_file c_to_a2 ir_to_module; do joined app/$name.f90 | keep $b/$name.f90; done
for name in ir_to_a2 object_file; do joined "$fortback/app/$name.f90" | keep $b/$name.f90; done
parts=$(cat src/fortran/library/files.txt)
own_names $(for part in $parts; do echo "$fortrt/src/$part"; done) | keep $b/library_source.f90
own_names $(for part in $parts; do [ "$part" = fortrt_system.f90 ] && echo "$fortrt/fortos/$part" || echo "$fortrt/src/$part"; done) | keep $b/library_fortos.f90
parts=src/fortran/library
vectors=
[ $processor = aarch64 ] || vectors=$parts/vector_state_$processor.a2
case $system-$processor in
  Darwin-*) calls="$parts/system_call_macos.a2 $parts/atomic_aarch64.a2" ;;
  *-aarch64) calls="$parts/system_call_aarch64.a2 $parts/atomic_aarch64.a2" ;;
  *) calls=$parts/system_call_$processor.a2 ;;
esac
# shellcheck disable=SC2086
cat src/program_start.a2 $parts/memory.a2 $calls $parts/float_state_$processor.a2 $vectors | keep $b/start.a2

build fortran_to_a2 by_f1 $b/fortran_to_a2.f90 $b/f1 chain/f1_runtime.a2
build store_library by_ffc $b/store_library.f90 $b/library_source.f90 $b/fortran_to_a2 $b/start.a2
jobs=
build library.$processor library $b/library_source.f90 $b/store_library & jobs="$jobs $!"
build library_fortos.$processor library $b/library_fortos.f90 $b/store_library & jobs="$jobs $!"
all_right $jobs
jobs=
for name in describe_file c_to_a2 ir_to_module ir_to_a2 object_file; do
  build $name by_ffc $b/$name.f90 $b/library.$processor $b/fortran_to_a2 $b/start.a2 & jobs="$jobs $!"
done
[ "${1:-}" = quick ] || { build ffc by_itself $b/fortran_to_a2.f90 $b/library.$processor $b/fortran_to_a2 $b/start.a2 & jobs="$jobs $!"; }
all_right $jobs

[ -n "$program" ] || exit 0
text "$program" $b/library.$processor | $run $b/ffc > $b/program.a2
cat $b/start.a2 $b/program.a2 | $run "$seed/a2" > $b/program
exec 9>&-
exec $run $b/program
