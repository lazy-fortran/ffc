! Calls with arguments of other types and shapes, as old programs have them. Only an option allows them
program old_arguments
  implicit none
  integer :: i
  real :: x(3)
  external :: show
  i = 7
  x = [1.5, 2.5, 3.5]
  call show(i, 1)
  call show(x, 3)
  call show(x(2), 2)
end program old_arguments
subroutine show(a, n)
  implicit none
  integer, intent(in) :: n
  integer, intent(in) :: a(*)
  print *, n, a(:n)
end subroutine show
