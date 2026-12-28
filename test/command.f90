!> command FFC WORK SOURCES: the command ffc and gfortran build the same program in the ways of the usual build tools. The programs
!> have to print the same and end with the same status.
program command
  implicit none
  character(len=*), parameter :: objects = 'numbers.o spline_module.o spline_procedure.o field.o main.o'
  character(len=400) :: ffc, work, sources
  call get_command_argument(1, ffc)
  call get_command_argument(2, work)
  call get_command_argument(3, sources)
  call compare('objects', '$F -o main '//objects//' by_c.o')
  call compare('archive', 'ar rc liball.a numbers.o spline_module.o spline_procedure.o field.o by_c.o && '// &
               '$F -o main main.o -L. -lall')
  call compare('shared library', '$F -shared -o libnumbers.so numbers.o by_c.o && '// &
               '$F -o main main.o spline_module.o spline_procedure.o field.o -L. -lnumbers -Wl,-rpath,.')
  print '(a)', 'command ffc: 3 ways to link give programs that run as with gfortran'

contains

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
