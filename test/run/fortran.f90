!> The Fortran mode. Each program in test/fortran prints the same and ends with the same status as when gfortran translates it, or prints
!> its .expected, which is for what gfortran cannot translate. The compiler built with F1 and the one built with gfortran write the same
!> text. The programs of ffc, translated by ffc, do so too, which includes the Fortran mode itself. The random programs come from the
!> generator for F1, the first number is shown.
program test_fortran
  use test_tools
  implicit none
  character(len=*), parameter :: newline = new_line('a')
  character(len=*), parameter :: own(4) = [character(len=13) :: 'fortran_to_a2', 'store_library', 'c_to_a2', 'ir_to_a2']
  integer, parameter :: random_parts = 8, together = 3
  character(len=:), allocatable :: shared, names, path
  character(len=20) :: text
  integer :: first, i, count
  real :: chance
  call begin('fortran')
  shared = 'build/compiler/tests/fortran/0'
  if (part == 0) then
    call random_number(chance)
    first = int(chance*1e6)
    call save_text(work//'/first', number_text(first))
    call step('list of the programs', 'ls test/fortran/*.f90 > $work/names')
    call step('library', 'cat $library_source > $work/library.f90; $build/host-store_library < $work/library.f90 | '// &
              'cmp - $build/library.x86_64')
    call translate('fortran_to_a2', '$build/fortran_to_a2.f90', '$build/library.x86_64', shared//'/fortran_to_a2')
    call begin_parts()
    names = content(work//'/names')
    count = 0
    do while (len(names) > 0)
      path = first_line(names)
      count = count + 1
    end do
    print '(a,i0,a,i0,a)', 'Fortran: ', count, ' programs and random ones from ', first, &
      ' on as with gfortran, ffc translates itself to equal bytes'
    stop
  end if
  do i = 1, size(own)                                ! first, because they take longest
    if (is_mine(i)) call translate_again(trim(own(i)))
  end do
  text = content(shared//'/first')
  read (text, *) first
  do i = 1, random_parts
    if (is_mine(size(own) + i)) call test_random_programs(first + (i - 1)*together)
  end do
  names = content(shared//'/names')
  i = size(own) + random_parts
  do while (len(names) > 0)
    path = first_line(names)
    i = i + 1
    if (is_mine(i)) call compare(path)
  end do

contains

  subroutine translate(name, source, library, program)
    character(len=*), intent(in) :: name, source, library, program
    call step(name, 'cat '//source//' '//library//' > $work/in.f90 && '// &
              '$chain/starter $build/fortran_to_a2 < $work/in.f90 > $work/ours.a2')
    call step(name//' by the compiler of gfortran', '$build/host-fortran_to_a2 < $work/in.f90 > $work/host.a2')
    call step(name//': the compilers built with F1 and gfortran write different texts', 'cmp $work/ours.a2 $work/host.a2')
    call step(name//' in a2', 'cat $start $work/ours.a2 | $chain/starter $chain/a2 > '//program)
  end subroutine translate

  subroutine translate_again(name)
    character(len=*), intent(in) :: name
    call translate(name, '$build/'//name//'.f90', '$build/library.x86_64', '$work/own')
    call step(name//': ffc translated by ffc writes another text', &
              '$chain/starter '//shared//'/fortran_to_a2 < $work/in.f90 > $work/again.a2 && cmp $work/again.a2 $work/ours.a2')
  end subroutine translate_again

  subroutine compare(path)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: name, source, options, wanted
    integer :: status, status_of_whole, wanted_status
    name = path(index(path, '/', back=.true.) + 1:)
    source = content(path)
    call translate(name, path, '$build/library.x86_64', '$work/program')
    status = status_of('timeout 300 $chain/starter $work/program < /dev/null > $work/got 2> $work/got.messages')
    call translate(name//' with the library', path, shared//'/library.f90', '$work/program')
    status_of_whole = status_of('timeout 300 $chain/starter $work/program < /dev/null > $work/whole 2> $work/whole.messages')
    if (status /= status_of_whole .or. first_difference(work//'/got', work//'/whole') /= '') &
      call fail(name//': other output if the library is translated with the program')
    wanted = path(:len(path) - 4)//'.expected'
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
      call step(name//' by gfortran', 'rm -rf $work/modules && mkdir $work/modules && gfortran -w -fcoarray=single'//options// &
                ' -J $work/modules -o $work/host '//path//' $seed/tests/bytes.f90')
      wanted_status = status_of('timeout 300 $work/host < /dev/null > $work/wanted 2> $work/wanted.messages')
    end if
    if (first_difference(work//'/got', wanted) /= '') call fail(name//': '//first_difference(work//'/got', wanted))
    if (status /= wanted_status) call fail(name//': status '//number_text(status)//' instead of '//number_text(wanted_status))
  end subroutine compare

  !> The generator translates with FOLDER/f1 and FOLDER/a2, here with ffc behind these names. It adds the library of F1 to the text, which
  !> the line END separates
  subroutine test_random_programs(first)
    integer, intent(in) :: first
    character(len=*), parameter :: head = '#!/bin/sh'//newline
    call step('folder for random programs', 'mkdir -p $work/random')
    call save_text(work//'/random/f1', head//'cat - $build/library.x86_64 | '// &
                   '$chain/starter $build/fortran_to_a2 && echo "; END"'//newline)
    call save_text(work//'/random/a2', head//'sed ''/^; END$/,$d'' | cat $start - | $chain/starter $chain/a2'//newline)
    call save_text(work//'/random/run', head//'case $1 in */random/f1 | */random/a2) exec "$1";; '// &
                   '*) exec $chain/starter "$1";; esac'//newline)
    call step('random programs from '//number_text(first), 'cd $work/random && chmod +x f1 a2 run && cd - > /dev/null && '// &
              'RUN=$work/random/run RUNTIME=/dev/null FORTSEED=$seed timeout 600 $build/random_programs $work/random '// &
              number_text(first)//' '//number_text(together)//' > $work/random.log 2>&1 || { cat $work/random.log >&2; exit 1; }')
  end subroutine test_random_programs

end program test_fortran
