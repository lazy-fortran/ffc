!> F1, the first compiler from the seed. Built by gfortran with all checks it writes the same as built by F0, and it translates itself. Its
!> test programs give the right output, end with status 2 if they are stopped_ and are not translated if they are rejected_. Random
!> programs print the same as with gfortran.
program test_f1
  use test_tools
  use random_text, only: random_program
  implicit none
  character(len=:), allocatable :: names, path, name
  integer :: count, valid, seed, first
  real :: chance
  call begin('f1')
  call step('F1 by gfortran', 'gfortran -std=f2008 -Wall -Wextra -Werror -Wno-integer-division '// &
            '-fcheck=all -fsanitize=undefined '// &
            '-fno-sanitize-recover -J $work -o $work/host $fortseed/first_stage.f90 chain/f1.f90 $fortseed/tests/bytes.f90')
  call step('F1 by gfortran writes another text', '$work/host < $build/fortran_to_a2.f90 | cmp - $build/fortran_to_a2.a2')
  ! The Fortran of F0 is a part of that of F1
  call translate('F1 by itself', '$fortseed/first_stage.f90 chain/f1.f90', '$work/f1')
  call step('F1 by itself writes another text', &
            '$chain/starter $work/f1 < $build/fortran_to_a2.f90 | cmp - $build/fortran_to_a2.a2')
  call step('list of the programs', 'ls test/f1/*.f90 > $work/names')
  names = content(work//'/names')
  count = 0
  do while (len(names) > 0)
    path = first_line(names)
    name = path(index(path, '/', back=.true.) + 1:)
    if (index(name, 'rejected_') == 1) then
      call expect(name, '$chain/starter $build/f1 < '//path, 1)
    else
      call translate(name, path, '$work/program')
      if (index(name, 'stopped_') == 1) then
        call expect(name, '$chain/starter $work/program < /dev/null', 2)
      else
        path = path(:len(path) - 3)
        call step(name//': other output', '$chain/starter $work/program < '//path//'input | cmp - '//path//'expected')
      end if
    end if
    count = count + 1
  end do
  call random_number(chance)
  first = int(chance*1e6)
  valid = 0
  do seed = first, first + 4
    call test_random_program(seed)
  end do
  if (count == 0 .or. valid == 0) call fail('no valid programs')
  print '(a,i0,a,i0,a,i0,a)', 'F1: ', count, ' test programs, and ', valid, ' random ones from ', first, ' on as with gfortran'

contains

  subroutine translate(name, sources, program)
    character(len=*), intent(in) :: name, sources, program
    call step(name, 'cat '//sources//' | $chain/starter $build/f1 > $work/text.a2')
    call step(name//' in a2', 'cat $work/text.a2 chain/f1_runtime.a2 $fortseed/runtime.a2 | $chain/starter $chain/a2 > '//program)
  end subroutine translate

  subroutine expect(name, command, wanted)           ! this status and a message
    character(len=*), intent(in) :: name, command
    integer, intent(in) :: wanted
    integer :: status
    status = status_of(command//' > /dev/null 2> $work/messages')
    if (status /= wanted) call fail(name//': status '//number_text(status)//' instead of '//number_text(wanted))
    if (len(content(work//'/messages')) == 0) call fail(name//': no message')
  end subroutine expect

  subroutine test_random_program(seed)
    integer, intent(in) :: seed
    character(len=:), allocatable :: name
    name = 'random program '//number_text(seed)
    call save_text(work//'/random.f90', random_program(seed))
    call step(name//' by gfortran', 'cd $work && gfortran -O0 -w -fsanitize=undefined -fno-sanitize-recover '// &
              '-fcheck=all -o random random.f90 "$fortseed/tests/bytes.f90"')
    if (status_of('$work/random < /dev/null > $work/wanted 2> /dev/null') /= 0) return  ! a result outside of 32 bits: not valid
    valid = valid + 1
    call translate(name, '$work/random.f90', '$work/program')
    call step(name, 'timeout 20 $chain/starter $work/program < /dev/null > $work/got')
    if (first_difference(work//'/got', work//'/wanted') /= '') &
      call fail(name//': '//first_difference(work//'/got', work//'/wanted'))
  end subroutine test_random_program

end program test_f1
