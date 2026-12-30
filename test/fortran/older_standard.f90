!$fo language(2008)
! Constructs whose rules have other names in Fortran 2008: FORALL, DO CONCURRENT with a type, implied shapes, assumed size
program older_standard
  implicit none
  integer, parameter :: names(*) = [3, 1, 2], places(0:*) = [7, 8]
  integer, parameter :: table(-1:*, *) = reshape([1, 2, 3, 4], [2, 2])
  integer :: a(3), b(3, 2), i, j
  forall (i = 1:3) a(i) = 2*i
  forall (i = 1:3, j = 1:2, i /= j)
    b(i, j) = 10*i + j
  end forall
  forall (i = 1:2) b(i, i) = 0
  do concurrent (integer :: k = 1:3, k /= 2)
    a(k) = a(k) + 1
  end do
  call change(b, a, 3)
  print *, names, places, lbound(places), table, lbound(table)
  print *, a, b
contains
  subroutine change(x, y, n)
    integer, intent(in) :: n
    integer, intent(inout) :: x(n, *), y(*)
    y(1) = x(1, 2)
    x(3, 2) = y(3)
  end subroutine change
end program older_standard
