! With -std=f95 a later intrinsic procedure has no meaning, so its name is that of a procedure of the program
subroutine findloc()
  print *, 'findloc of the program'
end subroutine findloc

real function asinh(x)
  real :: x
  asinh = x + 1
end function asinh

program older_names
  implicit none
  integer, parameter :: code = 3
  real :: asinh
  logical :: goes_on
  call findloc()
  print *, asinh(1.0)
  goes_on = .true.
  if (goes_on) go to 10
  stop&
      &code
10 stop7
end program older_names
