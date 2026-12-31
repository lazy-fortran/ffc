! What gfortran rejects and ifx, flang or nvfortran take
program other_compilers
  use late, only: next
  implicit none
  integer :: i, total = 0
  integer*8, a
  real :: x
  doi = 1, 3
    total = total + i
  end do
  a = 3000000000
  x = 1.5
  if (total /= 6 .or. a <= 2147483647 .or. next(total) /= 7) stop 1
  if (abs(x - 1.5) > 0) stop 2
  print '(a)', 'right'
end program other_compilers
module late
  implicit none
contains
  integer function next(n)
    integer, intent(in) :: n
    next = n + 1
  end function next
end module late
