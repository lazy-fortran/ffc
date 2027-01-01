!> make_command [FOLDER]: puts the command ffc together, in build/ffc if no other folder is named, for Linux on x86-64 or macOS on ARM64. bin
!> has it also under the name gfortran and the names of C compilers, for build systems. It uses the programs that fo or fpm has built with this one, and
!> A2 from fortseed. Build all with a release profile first, because these programs then translate everything else.
program make_command
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  ! What nearly every program needs is one member of the archive, because the linker spends its time on their number
  character(len=*), parameter :: core = 'ffc_rt_stop.announce_text ffc_rt_format_rules.check_format ffc_rt_shapes.copy_box '// &
    'ffc_rt_transfer.begin ffc_rt_transfer.start ffc_rt_transfer.item ffc_rt_transfer.items ffc_rt_transfer.set_text '// &
    'ffc_rt_transfer.set_number ffc_rt_transfer.set_internal ffc_rt_transfer.get_number ffc_rt_transfer.second_letter '// &
    'ffc_rt_transfer.finish ffc_rt_transfer.finish_program ffc_rt_boxes.refit ffc_rt_boxes.gather ffc_rt_boxes.scatter '// &
    'ffc_rt_boxes.new_array ffc_rt_boxes.copy_elements ffc_rt_boxes.has_no_gaps'
  character(len=:), allocatable :: programs, folder, places, words, together
  logical :: for_x86_64, for_macos

  places = ''
  together = ''
  programs = argument(0)
  programs = programs(:index(programs, '/', back=.true.))
  folder = argument(1)
  if (folder == '') folder = 'build/ffc'
  call step('mkdir -p '//folder//'/bin '//folder//'/parts')
  places = 'programs='//programs//'; folder='//folder//'; parts='//folder//'/parts; library=src/fortran/library; '
  call find_dependencies()
  call find_target()
  call step('for name in ffc fortran_to_a2 describe_file; do cp $programs/$name $folder/$name.new && '// &
            'mv $folder/$name.new $folder/$name || exit 1; done')
  call step('mkdir -p $folder/include && cp src/ISO_Fortran_binding.h $folder/include/')
  call step('echo "      include ''omp_lib.h''" > $folder/include/omp_lib.h')
  call step('for name in ffc gfortran cc gcc c++ g++; do ln -sf ../ffc $folder/bin/$name; done')
  call translate_library()
  call make_library()
  call make_archive()
  call make_fortcheck()
  print '(a)', folder//'/bin has ffc and the same command as gfortran, gcc, cc, g++ and c++'

contains

  subroutine step(command)
    character(len=*), intent(in) :: command
    integer :: status
    call execute_command_line(places//command, exitstat=status)
    if (status == 0) return
    write (error_unit, '(a, i0, a)') 'make_command: status ', status, ' of '//places//command
    stop 1
  end subroutine step

  !> A command that needs nothing of the others up to the next do_together
  subroutine add(command)
    character(len=*), intent(in) :: command
    together = together//'{ '//command//'; } & all="$all $!"; '
  end subroutine add

  subroutine do_together()
    call step('all=; '//together//'bad=0; for job in $all; do wait $job || bad=1; done; exit $bad')
    together = ''
  end subroutine do_together

  function argument(number) result(word)
    integer, intent(in) :: number
    character(len=:), allocatable :: word
    integer :: length
    call get_command_argument(number, length=length)
    allocate (character(len=length) :: word)
    if (length > 0) call get_command_argument(number, word)
  end function argument

  !> bootstrap.sh knows where they are, or fetches them. It builds A2 and the starter, too
  subroutine find_dependencies()
    call step('sh bootstrap.sh places')
    places = places//'. ./build/compiler/places; '
  end subroutine find_dependencies

  !> The file target tells the command for which system it works. words: for the first line of a text
  subroutine find_target()
    character(len=40) :: target
    integer :: unit
    call step('case $(uname -s) in Darwin) system=macos ;; *) system=linux ;; esac; echo $processor-$system > $folder/target')
    open (newunit=unit, file=folder//'/target', status='old', action='read')
    read (unit, '(a)') target
    close (unit)
    for_x86_64 = target == 'x86_64-linux'
    for_macos = target == 'aarch64-macos'
    places = places//'target='//trim(target)//'; '
    words = ''
    if (.not. for_x86_64) words = ' processor(aarch64) has(fma)'
    if (for_macos) words = words//' system(macos)'
  end subroutine find_target

  !> These translations take nearly all the time
  subroutine translate_library()
    character(len=:), allocatable :: rename, others
    call choose_library('$fortrt/src/fortrt_system.f90', 'library.$processor')
    call step('{ '//first_line('')//'cat $parts/library.$processor.f90; } > $parts/library.$processor.new')
    call add('$programs/store_library < $parts/library.$processor.new > $folder/library.$processor')
    others = ''
    if (.not. for_x86_64) others = '_$processor'
    rename = ''
    if (for_x86_64) then                             ! see write_choice in c_calls.f90
      call choose_library('$fortrt/fortos/fortrt_system.f90', 'library_fortos')
      call add('{ '//first_line('')//'cat $parts/library_fortos.f90; } | $programs/store_library > $parts/library_fortos')
      rename = ' | sed ''s/ffc_rt_\(fast\|special\|complex\|quick\)\b/ffc_rt_plain_\1/g'''
      call add('{ '//first_line(' output(object) has(avx2) has(fma)')//'sed ''s/ffc_rt_\(fast\|special\|complex\|quick\)\b/ffc_rt_fma_\1/g'' '// &
               '$parts/library.$processor.f90; } | $programs/store_library > $parts/members_fma')
      call add('{ '//first_line(' output(object) has(avx2) has(fma)')//'cat $parts/library.$processor.f90; } | '// &
               '$programs/store_library > $parts/members_called')
    end if
    call add('{ '//first_line(' output(object)')//'cat $parts/library.$processor.f90'//rename// &
             '; } | $programs/store_library > $parts/members.new')
    call do_together()
    call step('sed ''/^\.global ffc_rt_transfer\.begin$/r src/object_finish'//others//'.a2'' $parts/members.new > $parts/members')
  end subroutine translate_library

  !> The library as ffc reads it behind a program, and what a file needs of it: the interfaces of the modules that it uses
  subroutine make_library()
    call step('$programs/make_library_parts $folder/library.$processor $folder/library.parts')
    if (for_x86_64) call step('$programs/make_library_parts $parts/library_fortos $folder/library_fortos.parts')
  end subroutine make_library

  !> In a program the library has other names than fortrt, which can also be a part of the program
  !! It has the kind 10 also on ARM64, where a program that asks for its digits gets 16, as with gfortran
  subroutine choose_library(system, name)
    character(len=*), intent(in) :: system, name
    call step('for part in $(cat $library/files.txt); do if [ $part = fortrt_system.f90 ]; then cat '//system// &
              '; else cat $fortrt/src/$part; fi || exit 1; done | sed ''s/fortrt_/ffc_rt_/g; s/selected_real_kind(18)/10/'' > $parts/'//name//'.f90')
  end subroutine choose_library

  function first_line(more) result(command)          ! for a text of the library
    character(len=*), intent(in) :: more
    character(len=:), allocatable :: command
    command = 'echo ''!$fo language(2023)'//words//more//'''; '
  end function first_line

  !> The library as an archive for object files of their own
  subroutine make_archive()
    character(len=:), allocatable :: pieces
    pieces = ' -target=$target $parts/functions $parts/descriptors $parts/start $parts/members'
    call add('{ '//first_line(' links(c) output(functions)')//'cat $folder/library.$processor; } | $programs/fortran_to_a2 '// &
              '> $parts/functions')
    if (for_x86_64) call step('{ cat src/closure_stubs.a2; echo :stubs; i=16; while [ $i -le 4096 ]; do '// &
        'printf ''41 bb %02x %02x 00 00 e9 >enter_closure 0f 1f 44 00 00\n'' $((i % 256)) $((i / 256)); i=$((i + 16)); done; } '// &
        '> $parts/stubs')                            ! mov r11d, i. jmp
    if (.not. for_x86_64) call step('{ cat src/closure_stubs.a2; echo :stubs; i=16; while [ $i -le 4096 ]; do '// &
        'w=$((1384120320 + 32*i + 16)); printf ''%02x %02x %02x %02x\njump enter_closure\n1f 20 03 d5 1f 20 03 d5\n'' '// &
        '$((w % 256)) $((w / 256 % 256)) $((w / 65536 % 256)) $((w / 16777216)); i=$((i + 16)); done; } > $parts/stubs')  ! movz w16, i
    if (for_macos) then
      call step('cat src/object_start_aarch64.a2 $parts/stubs src/object_system_macos.a2 $library/atomic_aarch64.a2 '// &
                '$library/float_state_aarch64.a2 > $parts/start')
    else if (for_x86_64) then
      call step('cat src/object_start.a2 src/c_addresses.a2 $parts/stubs $library/system_call_x86_64.a2 $library/float_state_x86_64.a2 > $parts/start')
    else
      call step('cat src/object_start_aarch64.a2 $parts/stubs src/object_system_aarch64.a2 $library/system_call_aarch64.a2 '// &
                '$library/atomic_aarch64.a2 $library/float_state_aarch64.a2 > $parts/start')
    end if
    if (for_x86_64) then
      ! Programs of their own, so that their loops work with lanes. The second one for -O3
      call add('{ '//first_line(' links(c) output(object) has(avx2) has(fma)')//'sed "s/fortrt_/ffc_rt_/" '// &
                '$library/lanes.f90; cat $folder/library.$processor; } | $programs/fortran_to_a2 > $parts/lanes')
      call add('{ '//first_line(' links(c) output(object) has(avx2) has(fma) functions(lanes)')// &
                'sed "s/fortrt_/ffc_rt_short_/" $library/lanes.f90; cat $folder/library.$processor; } | '// &
                '$programs/fortran_to_a2 > $parts/short_lanes')
      call add('{ '//first_line(' output(object)')//'cat $parts/library_fortos.f90'// &
               ' | sed ''s/ffc_rt_\(fast\|special\|complex\|quick\)\b/ffc_rt_plain_\1/g''; } | $programs/store_library | '// &
               'sed ''/^\.global ffc_rt_transfer\.begin$/r src/object_finish.a2'' > $parts/members_fortos')
      call add('{ '//first_line(' links(c) output(functions)')//'cat $parts/library_fortos; } | $programs/fortran_to_a2 | '// &
               'sed "s/ffc_memory/vector_known/g" > $parts/functions_fortos')
      pieces = pieces//' $parts/members_fma $parts/members_called $parts/lanes $parts/short_lanes'
    end if
    ! Procedures of the library that C and programs without its modules call. The library stands behind them, as behind a program
    call step('sed "s/use.* fortrt_omp_lib/use omp_lib/; s/fortrt_/ffc_rt_/g" $fortrt/src/fortrt_descriptors.f90 '// &
              '$fortrt/src/fortrt_omp_external.f90 > $folder/descriptors.f90')
    call add('{ '//first_line(' links(c) output(object)')//'cat $folder/descriptors.f90 $folder/library.$processor; } | '// &
              '$programs/fortran_to_a2 > $parts/descriptors')
    if (for_x86_64) call add('{ '//first_line(' links(c) output(object)')//'cat $folder/descriptors.f90 $parts/library_fortos; } | '// &
                             '$programs/fortran_to_a2 > $parts/descriptors_fortos')
    if (for_macos) then
      call add('{ '//first_line(' links(c) output(object)')//'cat $fortrt/macos/fortrt_linux_calls.f90 '// &
                '$folder/library.$processor; } | $programs/fortran_to_a2 > $parts/calls')
      call do_together()
      call step('$programs/make_archive $folder/libffc.new'//pieces//' $parts/calls && ranlib $folder/libffc.new && '// &
                'mv $folder/libffc.new $folder/libffc.a')
      return
    end if
    call do_together()
    if (for_x86_64) then                             ! see image_linker.f90
      call step('cat src/object_start_fortos.a2 src/c_addresses.a2 $parts/stubs $library/memory.a2 '// &
                '$library/system_call_fortos.a2 $library/float_state_x86_64.a2 > $parts/start_fortos && '// &
                '$programs/make_archive $folder/libffc_fortos.a -target=$target $parts/start_fortos $parts/functions_fortos '// &
                '$parts/descriptors_fortos $parts/members_fortos $parts/members_fma $parts/members_called $parts/lanes $parts/short_lanes')
    end if
    call step('$programs/make_archive $parts/all.a'//pieces)
    call step('ld -r $(for name in '//core//'; do echo "-u $name"; done) -o $parts/core.o $parts/all.a')
    call step('nm --defined-only $parts/core.o | sed "s/.* //" > $parts/core_names')
    call step('$programs/make_archive $parts/others.a -without=$parts/core_names'//pieces)
    call step('rm -f $parts/libffc.a; printf ''create %s\naddmod %s\naddlib %s\nsave\nend\n'' $parts/libffc.a $parts/core.o '// &
              '$parts/others.a | ar -M && mv $parts/libffc.a $folder/libffc.a')
  end subroutine make_archive

  !> fortcheck finds what -Wall warns about. fpm.toml names its commit
  subroutine make_fortcheck()
    call step('revision=$(sed -n ''s/^fortcheck = .*rev = "\([0-9a-f]*\)".*/\1/p'' fpm.toml); place=build/fortcheck-$revision; '// &
              'if [ ! -x $place/installed/bin/fortcheck ]; then mkdir -p $place && git -C $place init -q && '// &
              'git -C $place fetch -q --depth 1 https://github.com/lazy-fortran/fortcheck $revision && '// &
              'git -C $place -c advice.detachedHead=false checkout -qf FETCH_HEAD && cd $place && '// &
              '{ if command -v fpm > /dev/null; then fpm install --profile release --prefix $PWD/installed; '// &
              'else fo install --prefix $PWD/installed; fi; } > build.log 2>&1 || '// &
              '{ cat build.log >&2; exit 1; }; cd - > /dev/null; fi && '// &
              'cp $place/installed/bin/fortcheck $folder/fortcheck.new && mv $folder/fortcheck.new $folder/fortcheck')
  end subroutine make_fortcheck

end program make_command
