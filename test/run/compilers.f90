!> The compiler is ordinary Fortran: every compiler installed here accepts it without a warning
program test_compilers
  use test_tools
  implicit none
  integer :: i
  character(len=*), parameter :: years(3) = ['f2008', 'f2018', 'f2023']
  character(len=:), allocatable :: accepted, names, name
  call begin('compilers')
  if (part == 0) then
    call step('list of the programs', 'ls $build/*.f90 | grep -v /library_ > $work/names')
    call begin_parts()
    accepted = 'gfortran as Fortran 2008, 2018 and 2023'
    if (has('flang')) accepted = accepted//', Flang'
    if (has('lfortran')) accepted = accepted//', LFortran'
    print '(a)', 'all programs accepted by '//accepted
    stop
  end if
  names = content('build/compiler/tests/compilers/0/names')
  i = 0
  do while (len(names) > 0)
    name = first_line(names)
    call check(name, 'gfortran -pedantic -Wall -Werror -std='//years(1))
    call check(name, 'gfortran -pedantic -Wall -Werror -std='//years(2))
    call check(name, 'gfortran -pedantic -Wall -Werror -std='//years(3))
    if (has('flang')) call check(name, 'flang -std=f2018 -pedantic -Werror')
    ! external procedures without an interface are standard, LFortran wants an option for them
    if (has('lfortran')) call check(name, 'lfortran --no-style-suggestions --implicit-interface')
  end do

contains

  function has(compiler) result(answer)
    character(len=*), intent(in) :: compiler
    logical :: answer
    answer = status_of('command -v '//compiler//' > /dev/null') == 0
  end function has

  subroutine check(name, compiler)
    character(len=*), intent(in) :: name, compiler
    i = i + 1
    if (.not. is_mine(i)) return
    call step(name//' by '//compiler, &
              'cd $work && { '//compiler//' -c '//name//' -o file.o 2>&1 || { rm -f *.mod; exit 1; }; } >&2; '// &
              'rm -f *.mod')
  end subroutine check

end program test_compilers
