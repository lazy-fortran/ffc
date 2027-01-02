!> The command ffc and gfortran build the same program in the ways of the usual build tools. The programs
!> have to print the same and end with the same status.
program command
  use test_tools, only: begin, begin_parts, is_mine, part, program_of, step, status_of, folder => work
  implicit none
  character(len=*), parameter :: objects = 'numbers.o spline_module.o spline_procedure.o field.o main.o'
  character(len=400) :: ffc, work, sources
  integer :: checks = 0
  logical :: is_linux                                !! otherwise macOS, whose tools and C library lack some things
  call begin('command')
  is_linux = status_of('test $(uname) = Linux') == 0
  call get_environment_variable('PWD', sources)
  ffc = trim(sources)//'/build/compiler/tests/command/0/ffc/bin/gfortran'
  work = trim(sources)//'/'//folder
  sources = trim(sources)//'/test/command'
  if (part == 0) then
    call step('make_command', program_of('make_command')//' $work/ffc')
    call begin_parts()
    print '(a)', 'command ffc: 3 ways to link give programs that run as with gfortran, types, procedures and data are the same '// &
      'in all object files, -Wall warns about a missing value, '// &
      'all mistakes of a file are shown, -fdefault-integer-8 and -fdefault-real-8 give the numbers of gfortran, '// &
      'C calls procedures without bind(c), and shares variables, descriptors and callbacks with Fortran, '// &
      'options for fixed form do what they do with gfortran, and -fopenmp gives threads with the results of gfortran'
    stop
  end if
  if (is_next()) call compare('objects', '$F -o main '//objects//' by_c.o')
  if (is_next()) call compare('archive', 'ar rc liball.a numbers.o spline_module.o spline_procedure.o field.o by_c.o && '// &
               '$F -o main main.o -L. -lall')
  if (is_next()) call compare('shared library', '$F -shared -o libnumbers.so numbers.o by_c.o && '// &
               '$F -o main main.o spline_module.o spline_procedure.o field.o -L. -lnumbers -Wl,-rpath,.')
  if (is_next()) call check_separate_files()
  if (is_next()) call check_memory()
  if (is_next()) call check_warnings()
  if (is_next()) call check_errors()
  if (is_next()) call check_kinds()
  if (is_next()) call check_fixed_form()
  if (is_next()) call check_run_time_checks()
  if (is_next()) call check_preprocessor()
  if (is_next()) call check_processors()
  if (is_next()) call check_equal_operations()
  if (is_next()) call check_products()
  if (is_next()) call check_sums()
  if (is_next()) call check_rounds()
  if (is_next()) call check_module_files()
  if (is_next()) call check_older_standards()
  if (is_next()) call check_templates()
  if (is_next()) call check_functions()
  if (is_next()) call check_fused()
  if (is_next()) call check_side_by_side()
  if (is_next()) call check_calls_from_c()
  if (is_next()) call check_threads()
  if (is_next()) call check_files()
  if (is_next() .and. is_linux) call check_fortos()
  if (is_next() .and. is_linux) call check_jumps()
  if (is_next()) call check_with_c('data_for_c')
  if (is_next()) call check_with_c('data_of_c')
  if (is_next()) call check_with_c('descriptors')
  if (is_next()) call check_with_c('callbacks')
  if (is_next()) call check_with_c('recursive_callbacks')
  if (is_next()) call check_with_c('any_arguments')
  if (is_next()) call check_with_c('long_numbers')
  if (is_next()) call check_with_c('registers')

contains

  function is_next() result(answer)                  ! whether this process does the next check, in its own folder
    logical :: answer
    checks = checks + 1
    answer = is_mine(checks)
  end function is_next

  ! Tables of types, pointers to procedures, common blocks and calls without an interface have to agree between object files. In an
  ! archive in any order, and also if the linker gets no other object file that uses them
  subroutine check_separate_files()
    character(len=:), allocatable :: command
    command = ' && mkdir -p separate && cd separate && for s in types show calls main bodies use_bodies boxes use_boxes; do '// &
              '$F -w -c -o $s.o '//trim(sources)//'/separate/$s.f90 || exit 1; done && '// &
              '$F -o one main.o calls.o show.o types.o && rm -f libshared.a && ar rc libshared.a types.o calls.o && '// &
              '$F -o two main.o show.o libshared.a && '// &
              '$F -o three use_bodies.o bodies.o && ./three > three.output && '// &
              '$F -o four use_boxes.o boxes.o && ./four > four.output && '// &
              './one > one.output && ./two > two.output && cmp one.output two.output && cat one.output three.output four.output > '
    call run('separate files: gfortran', 'F=gfortran; cd '//trim(work)//command//'expected 2> messages')
    call run('separate files: ffc', 'F='//trim(ffc)//'; cd '//trim(work)//command//'output')
    call run('separate files: calls of short procedures are left', 'cd '//trim(work)//'/separate && nm use_bodies.o > names && '// &
             'grep -q " U _*bodies.first" names && ! grep -E " U _*bodies.(over|half|scaled|count_call|with_hidden|mean_real)$" names')
    call run('separate files: other output than with gfortran', 'cd '//trim(work)//'/separate && diff expected output')
  end subroutine check_separate_files

  subroutine check_memory()                          ! gfortran loses memory in some of these copies and crashes in others
    call run('procedures for signals', 'cd '//trim(work)//' && '//trim(ffc)//' -w -o signals '//trim(sources)// &
             '/signals.f90 && test "$(timeout 60 ./signals)" = right')
    call run('copies of arrays lose memory', 'cd '//trim(work)//' && '//trim(ffc)//' -w -o copies '//trim(sources)// &
             '/array_copies_memory.f90 && ./copies')
  end subroutine check_memory

  subroutine check_warnings()                        ! of a mistake that only the whole program shows
    character(len=:), allocatable :: start
    start = 'cd '//trim(work)//' && mkdir -p warnings && cd warnings && F='//trim(ffc)//'; '
    call run('warnings: does not compile', start//'for s in pair_module pair; do '// &
             '$F -Wall -c '//trim(sources)//'/$s.f90 || exit 1; done')
    call run('warnings: none, or the wrong place', start//'$F -Wall -o pair pair.o pair_module.o 2> messages && '// &
             'test "$(grep -c warning: messages)" = 1 && grep -q "pair.f90:9:15: warning: .*wrong%second" messages')
    call run('warnings: no error with -Werror', start//'! $F -Wall -Werror -o pair pair.o pair_module.o 2> messages')
    call run('warnings: without an option', start//'$F -o pair pair.o pair_module.o 2> messages && ! test -s messages')
    ! ffc a.f90 checks the file itself, with its directives, and builds it in spite of what it finds
    call run('safe Fortran: not checked, or the wrong places', 'cd '//trim(work)//' && F='//trim(ffc)//'; S='//trim(sources)// &
             '/unsafe_places.f90; $F -fopenmp -o places $S 2> messages && test -x places && '// &
             'test "$(grep -c warning: messages)" = 2 && grep -q "places.f90:12:15: warning: .*work .leak" messages && '// &
             'grep -q "places.f90:17:5: warning: .*total .data-race" messages && '// &
             'grep -q "^ffc: 1 place(s) not proven" messages && $F -Wstrict -fopenmp -o places $S 2> messages && '// &
             'grep -q "places.f90:19:33: warning: perhaps has no value: last" messages && '// &
             '$F -w -fopenmp -o places $S 2> messages && ! grep -q . messages')
  end subroutine check_warnings

  subroutine check_errors()                          ! each with its line, in the order in which the front end finds them
    character(len=:), allocatable :: start
    start = 'cd '//trim(work)//' && mkdir -p errors && cd errors && F='//trim(ffc)//'; '// &
            '$F -c '//trim(sources)//'/pair_module.f90 && ! $F -c '//trim(sources)//'/mistakes.f90 2> messages && '
    call run('errors: not both, or other text', start//'test "$(grep -c ": error: " messages)" = 2 && '// &
             'grep -q "mistakes.f90:5:5: error: " messages && grep -q "mistakes.f90:6:18: error: " messages && '// &
             'grep -q "^  6 |   call set_first(1.0)" messages && ! grep -q STOP messages')
    call run('errors: without the option, or not all', 'cd '//trim(work)//'/errors && ! '//trim(ffc)// &
             ' -c -fdec-structure '//trim(sources)//'/mistakes_with_option.f90 2> all && '// &
             'test "$(sed -n "s/.*option.f90:\([0-9]*\):.*error: .*/\1/p" all | tr "\n" " ")" = "11 10 14 "')
    call run('errors: structures without names', 'cd '//trim(work)//'/errors && ! '//trim(ffc)// &
             ' -c -fdec-structure '//trim(sources)//'/structures_without_names.f90 2> all && '// &
             'test "$(sed -n "s/.*names.f90:\([0-9]*\):.*error: .*/\1/p" all | tr "\n" " ")" = "4 6 7 9 10 12 13 "')
    call run('errors: names without a type and -fimplicit-none', 'cd '//trim(work)//'/errors && '//trim(ffc)//' -c '// &
             trim(sources)//'/undeclared.f90 && ! '//trim(ffc)//' -c -fimplicit-none '//trim(sources)//'/undeclared.f90 2> all && '// &
             'grep -q "undeclared.f90:3:3: error: " all')
  end subroutine check_errors

  ! Each object file has its own instances of the templates in a module of another file
  subroutine check_templates()
    call run('templates of a module in another file', 'cd '//trim(work)//' && mkdir -p templates && cd templates && '// &
             'for s in pairs fill; do '//trim(ffc)//' -std=lfortran -c '//trim(sources)//'/templates/$s.f90 || exit 1; done && '// &
             trim(ffc)//' -o fill fill.o pairs.o && ./fill')
  end subroutine check_templates

  subroutine check_kinds()
    character(len=:), allocatable :: programs
    programs = '; for D in "" -fdefault-double-8; do $F -fdefault-integer-8 -fdefault-real-8 $D -o kinds '//trim(sources)// &
               '/kinds.f90 2>&1 && ./kinds || exit 1; done > kinds.'
    call run('default kinds: gfortran', 'cd '//trim(work)//' && F=gfortran'//programs//'expected')
    call run('default kinds: ffc', 'cd '//trim(work)//' && F='//trim(ffc)//programs//'output')
    call run('default kinds: other output than with gfortran', 'cd '//trim(work)//' && diff kinds.expected kinds.output')
    programs = '; for D in -freal-4-real-8 -freal-4-real-16 -freal-8-real-4 "-freal-8-real-16 -freal-4-real-8"; do '// &
               '$F -w -fno-range-check $D -o changed '//trim(sources)//'/changed_kinds.f90 && ./changed || exit 1; done > changed.'
    call run('changed kinds: gfortran', 'cd '//trim(work)//' && F=gfortran'//programs//'expected')
    call run('changed kinds: ffc', 'cd '//trim(work)//' && F='//trim(ffc)//programs//'output')
    call run('changed kinds: other output than with gfortran', 'cd '//trim(work)//' && diff changed.expected changed.output')
    programs = ' -w -fdec -fbackslash -o widths '//trim(sources)//'/old_widths.f90 && ./widths > widths.'
    call run('usual widths of formats: gfortran', 'cd '//trim(work)//' && gfortran'//programs//'expected')
    call run('usual widths of formats: ffc', 'cd '//trim(work)//' && '//trim(ffc)//programs//'output')
    call run('usual widths of formats: other output', 'cd '//trim(work)//' && diff widths.expected widths.output')
    programs = '; for D in "-finit-integer=-7 -finit-real=inf -finit-character=89 -finit-logical=true" '// &
               '"-finit-local-zero -fno-automatic -fno-sign-zero" '// &
               '"-finit-integer=2 -finit-real=nan -finit-character=48 -finit-logical=false"; do '// &
               '$F -w -finit-derived $D -o unset '//trim(sources)//'/unset_values.f90 && ./unset || exit 1; done > unset.'
    call run('variables without a value: gfortran', 'cd '//trim(work)//' && F=gfortran'//programs//'expected')
    call run('variables without a value: ffc', 'cd '//trim(work)//' && F='//trim(ffc)//programs//'output')
    call run('variables without a value: other output', 'cd '//trim(work)//' && diff unset.expected unset.output')
    programs = '; for D in "" -fno-align-commons; do $F -w $D -o commons '//trim(sources)// &
               '/aligned_commons.f90 && ./commons || exit 1; done > commons.'
    call run('places in common blocks: gfortran', 'cd '//trim(work)//' && F=gfortran'//programs//'expected')
    call run('places in common blocks: ffc', 'cd '//trim(work)//' && F='//trim(ffc)//programs//'output')
    call run('places in common blocks: other output', 'cd '//trim(work)//' && diff commons.expected commons.output')
    programs = ' -w -finit-logical=false -fno-realloc-lhs -fno-automatic -fcheck=bounds -c -o own.o '//trim(sources)// &
               '/own_options.f90 && $F -w -fno-realloc-lhs -frealloc-lhs -c -o rest.o '//trim(sources)// &
               '/without_options.f90 && '// &
               '$F own.o rest.o -o own && ./own > own.'
    call run('options of one file: gfortran', 'cd '//trim(work)//' && F=gfortran && $F'//programs//'expected')
    call run('options of one file: ffc', 'cd '//trim(work)//' && F='//trim(ffc)//' && $F'//programs//'output')
    call run('options of one file: other output', 'cd '//trim(work)//' && diff own.expected own.output')
  end subroutine check_kinds

  subroutine check_fixed_form()                      ! the options change what a line means
    call run('fixed form: other output than gfortran', 'cd '//trim(work)//' && mkdir -p fixed && cd fixed && '// &
             'for f in gfortran '//trim(ffc)//'; do for o in "-ffixed-line-length-none -fd-lines-as-code" '// &
             '"-ffixed-line-length-100 -fd-lines-as-comments"; do $f $o -o long '//trim(sources)//'/long_lines.f && '// &
             './long || exit 1; done > out.$(basename $f).$(dirname $f | wc -c); done && test $(ls out.* | wc -l) = 2 && '// &
             'cmp out.*')
    call run('fixed form: words without blanks', 'cd '//trim(work)//'/fixed && for f in gfortran '//trim(ffc)//'; do '// &
             '$f -w -o words '//trim(sources)//'/words_without_blanks.f && ./words > words.$(basename $f) || exit 1; done && '// &
             'cmp words.gfortran words.'//trim(ffc(index(ffc, '/', back=.true.) + 1:)))
  end subroutine check_fixed_form

  subroutine check_run_time_checks()                 ! -fcheck=all finds each mistake with the same text and, if both give it, line
    call run('run-time checks: other output than with gfortran', 'cd '//trim(work)//' && mkdir -p checks && cd checks && '// &
             'cp '//trim(sources)//'/planted_mistakes.f90 . && gfortran -w -fcheck=all -o expected planted_mistakes.f90 && '// &
             trim(ffc)//' -w -fcheck=all -o found planted_mistakes.f90 && for i in $(seq 0 26); do '// &
             'for p in expected found; do ./$p $i 2>&1 | sed -n ''/^At line/p;/^Fortran runtime/p;/^ /p'' > $p.$i; done; '// &
             'grep -q "^At" expected.$i || sed -i.old "/^At/d" found.$i; '// &       ! the library of gfortran gives no line
             'test -s expected.$i && cmp expected.$i found.$i || exit 1; done')
  end subroutine check_run_time_checks

  subroutine check_preprocessor()
    character(len=:), allocatable :: build
    build = ' -w -DGIVEN=1000 -o preprocessed '//trim(sources)//'/preprocessor/main.F90 && ./preprocessed > preprocessed.'
    call run('preprocessor: other output than with gfortran', 'cd '//trim(work)//' && gfortran'//build//'expected && '// &
             trim(ffc)//build//'output && diff preprocessed.expected preprocessed.output')
    call run('preprocessor: mistakes are found', 'cd '//trim(work)//' && refuse() { printf "$1\\nend\\n" > refused.F90; '// &
             '! '//trim(ffc)//' -w -c refused.F90 2> refused.txt && grep -q "^refused.F90:$2:.*$3" refused.txt; } && '// &
             'refuse "#if 1" 1 unterminated && refuse "\\n#error no" 2 "no" && refuse "#else" 1 "without #if" && '// &
             'refuse "#define F(x) x\\nF(1,2)" 2 "2 arguments instead of 1" && refuse "#include \"none.h\"" 1 "No such file" && '// &
             'refuse "#if 1/0\\n#endif" 1 "division by zero"')
  end subroutine check_preprocessor

  subroutine check_processors()                      ! products and sums with one rounding only where the options allow it
    call run('processors: other roundings', 'cd '//trim(work)//' && mkdir -p processors && cd processors && F='//trim(ffc)// &
             ' && S='//trim(sources)//'/processors.f90 && one() { $F -w -O2 "$@" -o p $S && '// &
             'test "$(./p)" = "one rounding"; }; two() { $F -w -O2 "$@" -o p $S && test "$(./p)" = "two roundings"; }; '// &
             'if test $(uname -m) != x86_64; then one && two -ffp-contract=off; exit; fi; two && two -march=x86-64 && two -march=x86-64-v2 && $F -w -O2 -march=x86-64-v3 -o p $S && '// &
             'if grep -q "^flags.* fma .* avx2 " /proc/cpuinfo; then one -march=x86-64-v3 && one -march=native && '// &
             'one -mavx2 -mfma && two -mavx2 && two -march=x86-64-v3 -ffp-contract=off && two -march=x86-64-v3 -mno-fma; fi')
    call run('processors: an unknown name is taken', '! '//trim(ffc)//' -march=unknown -c -o '//trim(work)//'/none.o '// &
             trim(sources)//'/processors.f90 2> '//trim(work)//'/unknown.txt && grep -q unknown '//trim(work)//'/unknown.txt')
  end subroutine check_processors

  subroutine check_equal_operations()                ! two at a time with AVX2, with the results of single ones
    call run('equal operations', 'cd '//trim(work)//' && mkdir -p equal && cd equal && S='//trim(sources)// &
             '/equal_operations.f90 && gfortran -O0 -ffp-contract=off -o p $S && ./p > expected && '// &
             'for o in "" $(test $(uname -m) != x86_64 || echo -march=x86-64-v3); do '//trim(ffc)//' -w -O2 -ffp-contract=off $o -o p $S || exit 1; '// &
             'if test -z "$o" || grep -q "^flags.* avx2 " /proc/cpuinfo; then ./p > output && '// &
             'diff expected output || exit 1; fi; done')
  end subroutine check_equal_operations

  subroutine check_products()                        ! with FMA: which ones get one rounding with their sum
    call run('products: rounded in front of a sum', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/rounding_of_products.f90 && m= && if test $(uname -m) = x86_64; then m=-march=x86-64-v3; '// &
             'grep -q "^flags.* fma .* avx2 " /proc/cpuinfo || exit 0; fi; '// &
             'while read expected o; do $F -w $m $o -o products $S && test "$(./products | tr -d " ")" = $expected || exit 1; done '// &
             '<<E'//new_line('a')//'TFFF'//new_line('a')//'TFFF -O2'//new_line('a')//'TFFF -O3'//new_line('a')// &
             'TTTT -Ofast'//new_line('a')//'TTTT -O2 -ffast-math'//new_line('a')//'TTTF -O2 -fno-protect-parens'//new_line('a')// &
             'TFFT -Ofast -fprotect-parens'//new_line('a')//'FFFF -O2 -ffp-contract=off'//new_line('a')// &
             'FFFF -O3 -ffp-model=strict'//new_line('a')//'E')
  end subroutine check_products

  subroutine check_sums()        ! the first four come from sum, dot_product and matmul, whose order is free, the others from loops
    call run('sums: the order of the elements', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/order_of_sums.f90 && for o in "-O3 -fno-associative-math" "-O3 -ffp-model=strict" "-Ofast -fno-associative-math" '// &
             '"-ffast-math -ffp-model=strict" "-O3 -fconventional"; do '// &
             '$F -w $o -o sums $S && test "$(./sums)" = " 15 15 15 15 15 15" || exit 1; done; '// &
             'if grep -q "^flags.* avx2 " /proc/cpuinfo; then for o in "-Ofast" "-O2 -ffast-math" "-O2 -fassociative-math"; do '// &
             '$F -w $o -o sums $S && test "$(./sums)" = " 24 24 24 24 24 24" || exit 1; done; for o in "" "-O3"; do '// &
             '$F -w $o -o sums $S && test "$(./sums)" = " 24 24 24 24 15 15" || exit 1; done; fi')
  end subroutine check_sums

  subroutine check_rounds()                          ! of do concurrent: who does them
    call run('do concurrent: on several threads', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/threads/concurrent_rounds.f90 && $F -w -o rounds $S && a=$(OMP_NUM_THREADS=1 ./rounds) && '// &
             'b=$(OMP_NUM_THREADS=4 ./rounds) && test "${a% *}" = "${b% *}" && test "${a##* }" = F && test "${b##* }" = T && '// &
             '$F -w -fconventional -o rounds $S && a=$(OMP_NUM_THREADS=4 ./rounds) && test "${a##* }" = F')
  end subroutine check_rounds

  subroutine check_module_files()                    ! they change with a short procedure only if others take it in place of the call
    call run('module files: with and without bodies', 'cd '//trim(work)//' && F='//trim(ffc)//' && mkdir -p bodies && cd bodies && '// &
             'for o in "-O0 -O2" "-fno-lto -O2"; do for n in 2 3; do '// &
             'printf "module m\ncontains\nreal function f(x)\nf = x*$n\nend\nend\n" > m.f90 && $F -w $o -c m.f90 && '// &
             'cp m.mod m$n.mod || exit 1; done; cmp -s m2.mod m3.mod; echo $?; done > answers && test "$(tr -d "\n" < answers)" = 10')
  end subroutine check_module_files

  subroutine check_older_standards()                 ! their rules have other names
    call run('older standards: other output than with gfortran', 'cd '//trim(work)//' && S='//trim(sources)// &
             '/older_standard.f90 && for o in f2008 f2018; do gfortran -w -std=$o -o older $S && ./older > older.expected && '// &
             trim(ffc)//' -w -std=$o -o older $S && ./older > older.output && diff older.expected older.output || exit 1; done')
    call run('older standards: names of later procedures', 'cd '//trim(work)//' && S='//trim(sources)//'/older_names.f90 && '// &
             'gfortran -w -std=f95 -o older $S && { ./older 2> stop; echo $?; cat stop; } > older.expected && '// &
             trim(ffc)//' -w -std=f95 -o older $S && { ./older 2> stop; echo $?; cat stop; } > older.output; '// &
             'diff older.expected older.output && ! '//trim(ffc)//' -w -std=f2008 -c $S 2> /dev/null')
    call run('-fpermissive takes what other compilers take, the standard does not', 'cd '//trim(work)//' && S='//trim(sources)// &
             '/other_compilers.f90 && '//trim(ffc)//' -w -fpermissive -o others $S && test "$(./others)" = right && ! '// &
             trim(ffc)//' -w -c $S 2> mistakes && test "$(sed -n "s/.*compilers.f90:\([0-9]*\):.*error: .*/\1/p" mistakes | '// &
             'sort -n | tr "\n" " ")" = "3 6 8 11 "')
    call run('Hollerith constants: other output than with gfortran', 'cd '//trim(work)//' && S='//trim(sources)// &
             '/hollerith_texts.f90 && gfortran -w -o texts $S && ./texts > texts.expected && '//trim(ffc)// &
             ' -w -o texts $S && ./texts > texts.output && diff texts.expected texts.output')
    if (is_linux) call run('output without memory', 'cd '//trim(work)//' && S='//trim(sources)//'/memory_limit.f90 && '// &
             'gfortran -w -o limit $S && ./limit > limit.expected && '//trim(ffc)//' -w -o limit $S && '// &
             './limit > limit.output && diff limit.expected limit.output')
    ! It checks itself: gfortran 16 does not give the changed copies back
    call run('sections with elements of several objects', 'cd '//trim(work)//' && '//trim(ffc)//' -w -o parts '//trim(sources)// &
             '/parts_of_objects.f90 && test "$(./parts)" = right')
    call run('constants without type', 'cd '//trim(work)//' && S='//trim(sources)//'/loose_constants.f90 && '// &
             'gfortran -w -fallow-invalid-boz -o loose $S && ./loose > loose.expected && '//trim(ffc)// &
             ' -w -fallow-invalid-boz -o loose $S && ./loose > loose.output && diff loose.expected loose.output && ! '// &
             trim(ffc)//' -w -c $S 2> /dev/null')
    call run('arguments of other types', 'cd '//trim(work)//' && S='//trim(sources)//'/old_arguments.f90 && '// &
             'for o in "-std=legacy" "-fallow-argument-mismatch"; do gfortran -w $o -o arguments $S && '// &
             './arguments > arguments.expected && '//trim(ffc)//' -w $o -o arguments $S && ./arguments > arguments.output && '// &
             'diff arguments.expected arguments.output || exit 1; done && ! '//trim(ffc)//' -w -c $S 2> /dev/null')
  end subroutine check_older_standards

  subroutine check_fused()                           ! x*y + z with operands from memory
    call run('fused operations: from memory', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/fused_from_memory.f90 && for o in "-O2" "-O2 -march=native" "-O3 -march=native"; do $F -w $o -o fused $S && '// &
             'test "$(./fused)" = "fused operations are right" || exit 1; done')
    call run('steps known at run time, and divisors', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/steps_in_lanes.f90 && for o in "-O0" "-O3" "-O3 -ffast-math" "-O3 -march=native" "-O3 -march=native -ffast-math"; do '// &
             '$F -w $o -o steps $S && test "$(./steps)" = "steps in lanes are right" || { echo "$o"; ./steps; exit 1; }; done')
    call run('sums of each length', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/sums_in_lanes.f90 && for o in "-O0" "-O3" "-O3 -ffast-math" "-O3 -march=native" "-O3 -march=native -ffast-math"; do '// &
             '$F -w $o -o sums $S && test "$(./sums)" = "sums are right" || { echo "$o"; ./sums; exit 1; }; done')
    call run('an array on both sides', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/both_sides.f90 && for o in "-O0" "-O3"; do '// &
             '$F -w $o -o both $S && test "$(./both)" = "both sides are right" || { echo "$o"; ./both; exit 1; }; done')
    call run('an array read and written in one loop', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/shifted_in_lanes.f90 && for o in "-O0" "-O3" "-O3 -march=native"; do '// &
             '$F -w $o -o shifts $S && test "$(./shifts)" = "shifts are right" || { echo "$o"; ./shifts; exit 1; }; done')
    call run('neighbours with other accesses between them', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/neighbours_apart.f90 && gfortran -w -O0 -o near $S && ./near > near.expected && '// &
             'for o in "-O0" "-O3" "-O3 -ffast-math" "-O3 -march=native"; do $F -w $o -o near $S && ./near > near.output && '// &
             'diff near.expected near.output || { echo "$o"; exit 1; }; done')
    call run('absent arguments in loops', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/absent_arguments.f90 && gfortran -w -o absent $S && ./absent > absent.expected && '// &
             'for o in "-O0" "-O3" "-O3 -march=native"; do $F -w $o -o absent $S && ./absent > absent.output && '// &
             'diff absent.expected absent.output || { echo "$o"; exit 1; }; done')
    call run('arrays of outer procedures', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/outer_arrays.f90 && gfortran -w -o outer $S && ./outer > outer.expected && '// &
             'for o in "-O0" "-O3" "-O3 -fopenmp"; do $F -w $o -o outer $S && ./outer > outer.output && '// &
             'diff outer.expected outer.output || { echo "$o"; exit 1; }; done')
    call run('select case with many cases', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/many_cases.f90 && for o in "-O0" "-O3"; do '// &
             '$F -w $o -o many $S && test "$(./many)" = "many cases are right" || { echo "$o"; ./many; exit 1; }; done')
    call run('transposed matrices', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/transposed.f90 && for o in "-O0" "-O3" "-O3 -march=native" "-fcheck=all"; do '// &
             '$F -w $o -o turned $S && test "$(./turned)" = "transposed matrices are right" || { echo "$o"; ./turned; exit 1; }; done')
  end subroutine check_fused

  subroutine check_side_by_side()                    ! elements side by side and columns of matrices, several at once
    call run('side by side: sections with each distance', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/rows_side_by_side.f90 && for o in "-O0" "-O2" "-O3" "-O3 -march=native"; do $F -w $o -o rows $S && '// &
             'test "$(./rows)" = "rows side by side are right" || exit 1; done')
    call run('side by side: products of matrices', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/columns_at_once.f90 && for o in "-O0" "-O2" "-O3" "-O3 -march=native"; do $F -w $o -o columns $S && '// &
             'test "$(./columns)" = "columns at once are right" && $F -w $o -fconventional -o columns $S && '// &
             'test "$(./columns ordered)" = "columns at once are right" || exit 1; done')
    call run('side by side: signs of products', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/signs_of_products.f90 && for o in "-O0" "-O3" "-O3 -march=native"; do $F -w $o -o signs $S && '// &
             'test "$(./signs)" = "the signs of products are right" || exit 1; done')
    call run('functions: zeros of bits', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/zeros_of_bits.f90 && for o in "-O0" "-O3" "-O3 -march=native"; do $F -w $o -o zeros $S && '// &
             'test "$(./zeros)" = "the zeros are right" || exit 1; done')
    call run('side by side: lanes in the code', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/lanes_of_sections.f90 && test $(uname -m) != x86_64 || { $F -w -fopenmp -O3 -march=x86-64-v3 -c -o sections.o $S && '// &
             'for p in rows parts; do objdump -d sections.o | sed -n "/lanes_of_sections.$p>:/,/^$/p" | '// &
             'grep -q "vfmadd.*pd.*ymm" || exit 1; done && objdump -d sections.o | '// &
             'sed -n "/lanes_of_sections.sixes>:/,/^$/p" | grep -q "vfmadd.*d *0x20(.*xmm"; }')
  end subroutine check_side_by_side

  subroutine check_functions()                       ! a program has none of the C library
    call run('functions: in lanes', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/functions_in_lanes.f90 && for o in "-O2" "-O3" "-O3 -march=native"; do $F -w $o -o functions $S && '// &
             'test "$(./functions)" = "functions in lanes are right" || exit 1; done')
    call run('functions: the same alone and in lanes', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/same_in_lanes.f90 && for o in "-O0" "-O2" "-O3 -march=native"; do $F -w $o -o same $S && '// &
             'test "$(./same)" = "alone and in lanes the same" || exit 1; done')
    call run('functions: with 113 bits nearly the same', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/elementary_functions.f90 && for o in "-O0" "-O2" "-O3" "-O3 -march=native"; do $F -w $o -o elementary $S && '// &
             'test "$(./elementary)" = "elementary functions are right" || exit 1; done')
    call run('functions: Bessel, gamma and complex ones, without libm', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='// &
             trim(sources)//'/special_functions.f90 && for o in "-O0" "-O2" "-O3 -march=native"; do $F -w $o -o special $S && '// &
             'test "$(./special)" = "special functions are right" && '// &
             '! { ldd special 2> /dev/null | grep "libm"; } || exit 1; done')
    call run('functions: for real32', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)// &
             '/short_functions.f90 && for o in "-O0" "-O2" "-O3 -march=native"; do $F -w $o -o short $S && '// &
             'test "$(./short)" = "short functions are right" || exit 1; done')
    call run('functions: behind the calls that give their operands', 'cd '//trim(work)//' && F='//trim(ffc)//' && S='// &
             trim(sources)//'/nested_short_loops.f90 && gfortran -w -o nested $S && ./nested > nested.expected && '// &
             'for o in "-O0" "-O2" "-O3 -march=native"; do $F -w $o -o nested $S && ./nested > nested.output && '// &
             'diff nested.expected nested.output || exit 1; done')
  end subroutine check_functions

  subroutine check_calls_from_c()                    ! main is in C. An object file, an archive and a shared library
    character(len=:), allocatable :: start
    start = 'cd '//trim(work)//' && F='//trim(ffc)//' && S='//trim(sources)//' && '
    call run('called by C: does not compile', start//'cc -c $S/calls_fortran.c && $F -c $S/called_by_c.f90 && '// &
             'rm -f libcalled.a && ar rc libcalled.a called_by_c.o && $F -shared -o libcalled.so called_by_c.o')
    call run('called by C: object file', start//'$F -o from_c calls_fortran.o called_by_c.o && ./from_c')
    call run('called by C: archive', start//'${F%gfortran}gcc -o from_c calls_fortran.o libcalled.a && ./from_c')
    call run('called by C: shared library', start//'cc -o from_c calls_fortran.o -L. -lcalled -Wl,-rpath,. && ./from_c')
  end subroutine check_calls_from_c

  !> Branches and loops around 1 to 60 statements, so that their jumps are as long as one byte of distance allows, and longer
  subroutine check_jumps()
    call run('jumps: does not compile', 'cd '//trim(work)//' && { for n in $(seq 60); do echo "subroutine s$n(x, y)"; '// &
      'echo "integer :: x, y, k"; echo "do k = 1, x"; echo "if (iand(k + y, 3) == 1) then"; '// &
      'for i in $(seq $n); do echo "y = ieor(iand(y, 65535)*5, k + $i)"; done; echo "else if (y > 9) then"; echo "y = y - $n"; echo "end if"; '// &
      'if [ $n -gt 9 ]; then echo "if (y == $n) exit"; fi; echo "end do"; echo "end"; done; '// &
      'echo "integer :: y = 3"; for n in $(seq 60); do echo "call s$n($n + 20, y)"; echo "print *, y"; done; echo "end"; } > jumps.f90 && '// &
      'gfortran -w -o jumps jumps.f90 && ./jumps > jumps.expected && for o in -O0 -O2 -O3; do '// &
      trim(ffc)//' -w $o -o jumps jumps.f90 && ./jumps > jumps.output && diff jumps.expected jumps.output > /dev/null || exit 1; done')
    call run('jumps: a near one is long', 'cd '//trim(work)//' && '//trim(ffc)//' -w -c -o jumps.o jumps.f90 && '// &
      'objdump -d jumps.o > jumps.text && grep -q " 7[0-9a-f] .. .*j" jumps.text && '// &
      '! grep -qE "(0f 8[0-9a-f]|e9) [0-6][0-9a-f] 00 00 00" jumps.text')
  end subroutine check_jumps

  subroutine check_fortos()
    call run('FortOS runtime call links', 'cd '//trim(work)//' && '//trim(ffc)// &
             ' --system=fortos -o native_system_call '//trim(sources)//'/native_system_call.f90')
    call run('missing FortOS module interface is diagnosed', 'cd '//trim(work)//' && ! '//trim(ffc)// &
             ' -w --system=fortos -o unknown_module_call '//trim(sources)//'/unknown_module_call.f90 2> missing-module.log && '// &
             'grep -q "error: cannot open the module file module_not_supplied.mod" missing-module.log')
    ! The same object files as in check_separate_files, from an archive, and a program with a status
    call run('program for FortOS', 'cd '//trim(work)//' && F='//trim(ffc)//'; rm -rf fortos && mkdir fortos && cd fortos && '// &
             'for s in types show calls main; do $F -w -c -o $s.o '//trim(sources)// &
             '/separate/$s.f90 && $F -w --system=fortos -c -o f_$s.o '//trim(sources)//'/separate/$s.f90 || exit 1; done && '// &
             'ar rc liball.a f_show.o f_types.o f_calls.o && '// &
             '$F -w -o loader '//trim(sources)//'/fortos_loader.f90 && '// &
             '$F -w -o on_linux main.o show.o types.o calls.o && '// &
             '$F -w --system=fortos -o on_fortos f_main.o liball.a && '// &
             './on_linux > linux.text && ./loader on_fortos > fortos.text && [ -s linux.text ] && cmp linux.text fortos.text && '// &
             '$F -w -O3 -fopenmp --system=fortos -c -o numbers.o '//trim(sources)//'/fortos_numbers.f90 && '// &
             '$F -w --system=fortos -o numbers numbers.o && ! nm numbers.o | grep -i threads && '// &
             '{ ./loader numbers > numbers.text; [ $? = 3 ]; } && [ "$(cat numbers.text)" = "11 45 210.5 text 7 29" ]')
  end subroutine check_fortos

  subroutine check_with_c(name)                      ! both print, so the order of the lines depends on their buffers
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: command
    command = ' -w -fallow-argument-mismatch -J. -o with_c '//trim(sources)//'/with_c/'//name//'.f90 '// &
              trim(sources)//'/with_c/'//name//'_c.c && ./with_c > lines && sort lines > '//name//'.'
    call run(name//': gfortran', 'cd '//trim(work)//' && gfortran'//command//'expected 2> /dev/null')
    call run(name//': ffc', 'cd '//trim(work)//' && '//trim(ffc)//command//'output')
    call run(name//': other output than with gfortran', 'cd '//trim(work)//' && diff '//name//'.expected '//name//'.output')
  end subroutine check_with_c

  subroutine check_threads()
    character(len=:), allocatable :: start, command
    start = 'cd '//trim(work)//' && S='//trim(sources)//'/threads && mkdir -p threads && cd threads && '
    command = ' -w -fopenmp -c $S/shared_state.f90 $S/threads.f90 && '
    call run('threads: gfortran', start//'gfortran'//command//'gfortran -fopenmp -o threads *.o && ./threads > expected')
    call run('threads: ffc', start//trim(ffc)//command//trim(ffc)//' -fopenmp -o threads *.o && ./threads > output')
    call run('threads: other output than with gfortran', start//'diff expected output')
    call run('threads: first and last values of the same variable', start//trim(ffc)//' -w -fopenmp -o first_and_last '// &
             '$S/first_and_last.f90 && test "$(timeout 60 ./first_and_last | tr -d '' '')" = 0')
    call run('threads: a counter of all in a loop', start//trim(ffc)//' -w -fopenmp -o counted $S/counted_together.f90 && '// &
             'timeout 60 ./counted')
    call run('threads: last values while others copy what is allocated', start//trim(ffc)//' -w -fopenmp -o last_allocated '// &
             '$S/last_allocated.f90 && test "$(timeout 60 ./last_allocated | tr -d '' '')" = 0')
    call run('threads: allocators of uses_allocators', start//trim(ffc)//' -w -fopenmp -o own_allocators '// &
             '$S/own_allocators.f90 && test "$(timeout 60 ./own_allocators)" = right')
    call run('threads: tasks of loops, procedures without the module', start//trim(ffc)//' -w -fopenmp -o task_loops '// &
             '$S/task_loops.f90 && test "$(OMP_NUM_THREADS=4 timeout 60 ./task_loops)" = right')
    call run('threads: as many as processors, and waiting ones sleep', start//trim(ffc)//' -w -fopenmp -o waiting '// &
             '$S/waiting_threads.f90 && test "$(unset OMP_NUM_THREADS; timeout 60 ./waiting)" = right')
    call run('threads: each form of atomic', start//trim(ffc)//' -w -fopenmp -O3 -o atomic $S/atomic_forms.f90 && '// &
             'test "$(OMP_NUM_THREADS=4 timeout 60 ./atomic | tr -d '' '')" = right')
    call run('threads: memory of the directives allocate, conditional last values', start//trim(ffc)//' -w -fopenmp -o placed '// &
             '$S/placed_memory.f90 && test "$(OMP_NUM_THREADS=4 timeout 60 ./placed)" = right')
    call run('threads: a tab behind the sentinel, #include "omp_lib.h"', start//trim(ffc)//' -w -fopenmp -o tabs '// &
             '$S/tabs_and_header.F && OMP_NUM_THREADS=4 ./tabs > /dev/null')
    call run('threads: words of directives in two lines', start//'gfortran -w -fopenmp -o words $S/split_words.f && '// &
             './words > words.expected && '//trim(ffc)//' -w -fopenmp -o words $S/split_words.f && ./words > words.output && '// &
             'diff words.expected words.output')
    call run('threads: the directive error', start//'for c in gfortran '//trim(ffc)//'; do $c -w -fopenmp -o stops '// &
             '$S/stop_with_error.f90 && { ./stops > /dev/null 2> stops.$(basename $c); test $? = 1; } || exit 1; done; '// &
             'cmp stops.gfortran stops.$(basename '//trim(ffc)//')')
    ! It checks itself, as metadirectives are new in gfortran 15
    call run('threads: directives that are chosen', start//trim(ffc)//' -w -fopenmp -o chosen $S/chosen_directives.f90 && '// &
             'test "$(./chosen)" = right')
    call run('threads: variants of a procedure', start//trim(ffc)//' -w -fopenmp -o variants $S/chosen_variants.f90 && '// &
             'test "$(./variants)" = right')
    call run('threads: own variables of a construct', start//trim(ffc)//' -w -fopenmp -o own $S/own_variables.f90 && '// &
             'test "$(./own)" = right')
    call run('threads: pointer with the address of an array of its own', start//trim(ffc)// &
             ' -w -fopenmp -fcray-pointer -o pointed $S/own_addresses.f90 && test "$(./pointed)" = right')
    call run('threads: without -fopenmp there is one', start//trim(ffc)//' -w -c $S/shared_state.f90 && printf ''%s\n'' '// &
             '"use shared_state" "!$omp parallel num_threads(3)" "!$omp critical" "print *, own" "!$omp end critical" '// &
             '"!$omp end parallel" end > one.f90 && '//trim(ffc)//' -o one one.f90 shared_state.o && test $(./one | wc -l) = 1')
  end subroutine check_threads

  subroutine check_files()
    character(len=:), allocatable :: start
    start = 'cd '//trim(work)//' && rm -rf files && mkdir -p files/inner && cd files && F='//trim(ffc)//'; S='//trim(sources)//'; '
    call run('named pipe: flush', start//'mkfifo pipe && $F -w -o named_pipe $S/named_pipe.f90 && timeout 10 ./named_pipe')
    call run('standard units: long lines', start//'$F -w -o standard_units $S/standard_units.f90 && '// &
             './standard_units write > written && ./standard_units < written && cat written | ./standard_units')
    ! An included file includes one beside the main source. The module function has no interface body
    call run('module function and included files', start//'cp $S/use_module_function.f90 main.f90 && '// &
             'echo "include ''second.inc''" > inner/first.inc && echo "print *, 1" > second.inc && cd inner && '// &
             '$F -w -c $S/module_function.f90 && $F -w -c ../main.f90 && $F -o main *.o && test $(./main | wc -l) = 1')
    call run('source in UTF-16 with the mark of its order', start//'{ printf ''\377\376'' && '// &
             'echo "print ''(a)'', ''right''; end" | iconv -f ascii -t utf-16le; } > wide.f90 && $F -o wide wide.f90 && '// &
             'test "$(./wide)" = right')
    call run('lines of a missing file and module', start//'printf ''\ninclude "none.inc"\nend\n'' > missing.f90 && '// &
             'printf ''\n\nuse none\nend\n'' > unknown.f90 && ! $F -c missing.f90 2> messages && '// &
             '! $F -c unknown.f90 2>> messages && grep -q "^missing.f90:2:" messages && grep -q "^unknown.f90:3:" messages')
  end subroutine check_files

  subroutine compare(title, link)
    character(len=*), intent(in) :: title, link
    call build(title, link, 'gfortran', 'expected')
    call build(title, link, trim(ffc), 'output')
    call run(title//': other output than with gfortran', 'cd '//trim(work)//' && diff expected output')
  end subroutine compare

  subroutine build(title, link, compiler, result)
    character(len=*), intent(in) :: title, link, compiler, result
    character(len=:), allocatable :: folder
    folder = trim(work)//'/'//result//'.d'
    call run(title//': '//compiler, 'F='//compiler//'; S='//trim(sources)//'; mkdir -p '//folder//'/modules && cd '//folder// &
             ' && for s in numbers spline_module spline_procedure field main; do'// &
             ' $F -O2 -fPIC -fopenmp -c -Jmodules $S/$s.f90 || exit 1; done && cc -fPIC -c $S/by_c.c && '//link// &
             ' && { ./main > ../'//result//' 2> errors; echo status $? | cat errors - >> ../'//result//'; }')
  end subroutine build

  subroutine run(title, line)
    character(len=*), intent(in) :: title, line
    integer :: status, started
    call execute_command_line(line, exitstat=status, cmdstat=started)
    if (status /= 0 .or. started /= 0) then
      print '(a)', 'FAIL: '//title
      stop 1
    end if
  end subroutine run

end program command
