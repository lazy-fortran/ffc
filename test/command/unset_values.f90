! Variables without a value, which the options -finit-... of gfortran give one, and variables that -fno-automatic keeps
module points
  type point
    integer :: i
    real :: x(2)
    character(2) :: name
    integer :: known = 3
  end type point
end module points
program unset_values
  use points
  implicit none
  integer, external :: count_calls
  type(point) :: p
  call show(2)
  print *, p%i, p%x, p%name, p%known, count_calls(5) + count_calls(5), sign(1.0, -0.0)
end program unset_values
subroutine show(n)
  use points
  implicit none
  integer, intent(in) :: n
  real :: r, a(3), b(n)
  double precision :: d(2, 2)
  integer :: i, j(2)
  integer(8) :: k
  character(4) :: c
  complex :: z
  logical :: l
  real(16) :: q
  type(point) :: p
  print *, r, a, b, d
  print *, i, j, k, c, z
  print *, l, q
  print *, p%i, p%x, p%name, p%known
end subroutine show
integer function count_calls(n)
  implicit none
  integer, intent(in) :: n
  integer :: calls
  if (n > 100) calls = 0
  calls = calls + n
  count_calls = calls
end function count_calls
