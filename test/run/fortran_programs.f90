!> The Fortran mode. Each program in test/fortran prints the same and ends with the same status as when gfortran translates it, or prints
!> its .expected, which is for what gfortran cannot translate. The compiler built with F1 and the one built with gfortran write the same
!> text. The quick test takes the prepared library, and with qemu-aarch64 the
!> programs do the same on ARM64. The slow one translates the library with each program, and the programs of ffc by
!> ffc, which includes the Fortran mode itself. A program of test/fortran that was right does not run again until it, or what is made of it,
!> changes. build/right has the checksums.
module fortran_programs
  use test_tools
  use random_text, only: random_program
  implicit none
  private
  public :: test_quickly, test_slowly
  character(len=*), parameter :: own(4) = [character(len=13) :: 'fortran_to_a2', 'store_library', 'c_to_a2', 'ir_to_a2']
  integer, parameter :: random_programs = 24
  character(len=*), parameter :: arm64 = 'build/compiler/tests/fortran/0/arm64'       ! with what programs for ARM64 need

contains

  !> The first number of the random programs is shown
  subroutine test_quickly()
    character(len=:), allocatable :: text
    integer :: first, i, count
    real :: chance
    call begin('fortran')
    if (part == 0) then
      count = number_of_programs()
      call build_hosts('fortran_to_a2')
      call random_number(chance)
      first = int(chance*1e6)
      call save_text(work//'/first', number_text(first))
      call prepare_arm64()
      call begin_parts()
      print '(a,i0,a,i0,a)', 'Fortran: ', count, ' programs and random ones from ', first, ' on as with gfortran'
      if (is_there(arm64//'/library')) print '(a)', 'ARM64: the same results'
      return
    end if
    text = content('build/compiler/tests/fortran/0/first')
    read (text, *) first
    do i = 1, random_programs
      if (is_mine(i)) call test_random_program(first + i - 1)
    end do
    call compare_all('$stored_library')
  end subroutine test_quickly

  subroutine test_slowly()
    character(len=*), parameter :: shared = 'build/compiler/tests/fortran_slow/0'
    integer :: i, count
    call begin('fortran_slow')
    if (part == 0) then
      count = number_of_programs()
      call build_hosts('fortran_to_a2 store_library')
      call step('library', 'text $library_source > $work/library.f90; $build/host-store_library < $work/library.f90 | '// &
                'cmp - $stored_library')
      call step('library with lanes', '{ echo ''!$fo language(2023) output(object) has(avx2) has(fma)''; cat $work/library.f90; } | '// &
                '$build/host-store_library > /dev/null')
      call translate('fortran_to_a2', '$build/fortran_to_a2.f90', '$stored_library', shared//'/fortran_to_a2')
      call begin_parts()
      print '(a,i0,a)', 'Fortran: ', count, ' programs with the whole library, ffc translates itself to equal bytes'
      return
    end if
    do i = 1, size(own)                              ! first, because they take longest
      if (is_mine(i)) call translate_again(trim(own(i)), shared//'/fortran_to_a2')
    end do
    call compare_all(shared//'/library.f90')
  end subroutine test_slowly

  !> A2 for x86-64 that writes instructions of ARM64, and the library. Only the programs need the emulator
  subroutine prepare_arm64()
    if (status_of('command -v qemu-aarch64 > /dev/null') /= 0) then
      if (status_of('test $processor = aarch64') /= 0) print '(a)', 'ARM64: NOT run, needs qemu-aarch64'
      return
    end if
    call step('chain for ARM64', 'sh $fortseed/bootstrap.sh aarch64 && mkdir -p '//arm64)
    call step('A2 for ARM64', 'cat $fortseed/a2.a2 $fortseed/aarch64/table.a2 | $run $chain/a2 > '//arm64//'/a2')
    call step('start for ARM64', 'cd src/fortran/library && cat ../../program_start.a2 memory.a2 system_call_aarch64.a2 '// &
              'atomic_aarch64.a2 float_state_aarch64.a2 > $OLDPWD/'//arm64//'/start.a2')
    call step('library for ARM64', '{ echo ''!$fo language(2023) processor(aarch64)''; cat $library_source; } | '// &
              '$run $build/store_library > '//arm64//'/library')
  end subroutine prepare_arm64

  function runs_on_arm64(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    character(len=*), parameter :: ask_for_halting(2) = ['exception_lists.f90', 'ieee_modules.f90   ']  ! x86-64 halts, ARM64 not
    answer = is_there(arm64//'/library') .and. .not. any(ask_for_halting == name)
  end function runs_on_arm64

  !> The first line of a program can be about its language
  subroutine translate_for_arm64(name, path)
    character(len=*), intent(in) :: name, path
    call step(name//' for ARM64', '{ if head -n 1 '//path//' | grep -q ''^!$fo''; then sed ''1s/$/ processor(aarch64)/'' '//path// &
              '; else echo ''!$fo language(2023) processor(aarch64)''; cat '//path//'; fi; cat '//arm64//'/library; } | '// &
              '$build/host-fortran_to_a2 > $work/arm64.a2')
  end subroutine translate_for_arm64

  !> The same status and output as on x86-64
  subroutine compare_with_arm64(name, status)
    character(len=*), intent(in) :: name
    integer, intent(in) :: status
    integer :: status_on_arm64
    call step(name//' in a2 for ARM64', 'cat '//arm64//'/start.a2 $work/arm64.a2 | '// &
              '$run '//arm64//'/a2 > $work/program.arm64')
    status_on_arm64 = status_of('timeout 300 $(cat $fortseed/build/aarch64/run) $work/program.arm64 < /dev/null '// &
                                '> $work/got.arm64 2> $work/arm64.messages')
    if (first_difference(work//'/got.arm64', work//'/got') /= '') &
      call fail(name//' on ARM64: '//first_difference(work//'/got.arm64', work//'/got'))
    if (status_on_arm64 /= status) &
      call fail(name//' on ARM64: status '//number_text(status_on_arm64)//' instead of '//number_text(status))
  end subroutine compare_with_arm64

  integer function number_of_programs() result(count)
    character(len=:), allocatable :: names, path
    names = programs()
    count = 0
    do while (len(names) > 0)
      path = first_line(names)
      count = count + 1
    end do
  end function number_of_programs

  function programs() result(names)
    character(len=:), allocatable :: names
    call step('list of the programs', 'ls test/fortran/*.f90 > $work/names')
    names = content(work//'/names')
  end function programs

  subroutine compare_all(library)
    character(len=*), intent(in) :: library
    character(len=:), allocatable :: names, path
    integer :: i
    names = programs()
    i = 0
    do while (len(names) > 0)
      path = first_line(names)
      i = i + 1
      if (is_mine(i)) call compare(path, library)
    end do
  end subroutine compare_all

  subroutine translate(name, source, library, program)
    character(len=*), intent(in) :: name, source, library, program
    call write_text(name, source, library)
    call assemble(name, program)
  end subroutine translate

  subroutine write_text(name, source, library)
    character(len=*), intent(in) :: name, source, library
    call step(name, 'text '//source//' '//library//' > $work/in.f90 && '// &
              '$run $build/fortran_to_a2 < $work/in.f90 > $work/ours.a2')
    call step(name//' by the compiler of gfortran', '$build/host-fortran_to_a2 < $work/in.f90 > $work/host.a2')
    call step(name//': the compilers built with F1 and gfortran write different texts', 'cmp $work/ours.a2 $work/host.a2')
  end subroutine write_text

  subroutine assemble(name, program)
    character(len=*), intent(in) :: name, program
    call step(name//' in a2', 'cat $start $work/ours.a2 | $run $chain/a2 > '//program)
  end subroutine assemble

  subroutine translate_again(name, translated)
    character(len=*), intent(in) :: name, translated  ! ffc, translated by ffc
    call translate(name, '$build/'//name//'.f90', '$stored_library', '$work/own')
    call step(name//': ffc translated by ffc writes another text', &
              '$run '//translated//' < $work/in.f90 > $work/again.a2 && cmp $work/again.a2 $work/ours.a2')
  end subroutine translate_again

  subroutine compare(path, library)
    character(len=*), intent(in) :: path, library
    character(len=:), allocatable :: name, source, options, wanted, files, mark
    integer :: status, wanted_status, status_of_gfortran
    logical :: needs_arm64
    name = path(index(path, '/', back=.true.) + 1:)
    source = content(path)
    wanted = path(:len(path) - 4)//'.expected'
    files = path//' $work/ours.a2 $start $chain/a2 $fortseed/tests/bytes.f90'
    if (is_there(wanted)) files = files//' '//wanted
    call write_text(name, path, library)
    needs_arm64 = .false.
    if (library == '$stored_library') needs_arm64 = runs_on_arm64(name)
    if (needs_arm64) then
      call translate_for_arm64(name, path)
      files = files//' $work/arm64.a2 '//arm64//'/start.a2 '//arm64//'/a2'
    end if
    mark = merge('fortran     ', 'fortran_slow', library == '$stored_library')
    mark = trim(mark)//'/'//name
    if (was_right(mark, files)) return
    call assemble(name, '$work/program')
    status = status_of('timeout 300 $run $work/program < /dev/null > $work/got 2> $work/got.messages')
    wanted_status = 0
    if (.not. is_there(wanted)) then
      wanted = work//'/wanted'
      options = ' -std=f2018'
      if (index(source, '!$fo language(gnu)') == 1) options = ' -std=gnu -fcray-pointer'
      if (index(source(:min(60, len(source))), 'structures(dec) formats(old)') > 0) then
        options = options//' -fdec'
      else if (index(source(:min(40, len(source))), 'structures(dec)') > 0) then
        options = options//' -fdec-structure'
      end if
      if (index(name, '_too_short.f90') > 0) options = options//' -fcheck=all'
      status_of_gfortran = status_of('rm -rf $work/modules && mkdir $work/modules && gfortran -w -fcoarray=single'//options// &
                                     ' -J $work/modules -o $work/host '//path//' $fortseed/tests/bytes.f90 2> $work/messages')
      if (status_of_gfortran /= 0 .and. index(content(work//'/messages'), 'real kind 10 at') > 0) then
        print '(a)', name//': NOT compared, this gfortran has no real(10), a kind of x86-64 only'
        return
      end if
      if (status_of_gfortran /= 0) call fail(name//' by gfortran: '//content(work//'/messages'))
      wanted_status = status_of('timeout 300 $work/host < /dev/null > $work/wanted 2> $work/wanted.messages')
    end if
    if (first_difference(work//'/got', wanted) /= '') call fail(name//': '//first_difference(work//'/got', wanted))
    if (status /= wanted_status) call fail(name//': status '//number_text(status)//' instead of '//number_text(wanted_status))
    if (needs_arm64) call compare_with_arm64(name, status)
    call note_right(mark)
  end subroutine compare

  subroutine test_random_program(seed)
    integer, intent(in) :: seed
    character(len=:), allocatable :: name
    integer :: status
    name = 'random program '//number_text(seed)
    call save_text(work//'/random.f90', random_program(seed))
    call step(name//' by gfortran', 'cd $work && gfortran -O0 -w -fsanitize=undefined -fno-sanitize-recover '// &
              '-fcheck=all -o host random.f90 "$fortseed/tests/bytes.f90"')
    if (status_of('$work/host < /dev/null > $work/wanted 2> /dev/null') /= 0) return  ! a result outside of 32 bits: not valid
    call translate(name, '$work/random.f90', '$stored_library', '$work/program')
    status = status_of('timeout 60 $run $work/program < /dev/null > $work/got 2> $work/got.messages')
    if (first_difference(work//'/got', work//'/wanted') /= '') &
      call fail(name//': '//first_difference(work//'/got', work//'/wanted'))
    if (status /= 0) call fail(name//': status '//number_text(status))
    if (.not. runs_on_arm64(name)) return
    call translate_for_arm64(name, work//'/random.f90')
    call compare_with_arm64(name, status)
  end subroutine test_random_program

end module fortran_programs
