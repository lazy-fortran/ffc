!$fo language(gnu)
! Cray pointers of a module, to procedures and as memory from malloc. Arguments with %val
module places
  implicit none
  real :: a
  integer :: v(3)
  pointer (at_a, a)
  pointer (at_v, v)
end module places
program addresses
  use places
  implicit none
  interface
    real function chosen(x)
      real, intent(in) :: x
    end function chosen
    real function twice(x)
      real, intent(in) :: x
    end function twice
    subroutine by_value(i, x)
      integer, value :: i
      real(8), value :: x
    end subroutine by_value
  end interface
  integer, external :: count_up, any_count
  real :: z
  integer :: many(5) = [1, 2, 3, 4, 5], n(2)
  pointer (at_chosen, chosen), (at_count, any_count), (at_n, n)
  z = 1
  at_a = loc(z)
  a = 42
  at_v = loc(many(2))
  print *, z, v
  at_chosen = loc(twice)
  print *, chosen(2.5)
  at_count = loc(count_up)
  print *, any_count(7)
  at_n = malloc(8)
  n = [3, 4]
  print *, sum(n)
  call free(at_n)
  call by_value(%val(many(3)), %val(2.5d0))
end program addresses
real function twice(x)
  real, intent(in) :: x
  twice = 2*x
end function twice
integer function count_up(i)
  integer :: i
  count_up = i + 1
end function count_up
subroutine by_value(i, x)
  integer, value :: i
  real(8), value :: x
  print *, i, x
end subroutine by_value
