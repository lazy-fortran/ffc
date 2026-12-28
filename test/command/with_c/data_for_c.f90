module m
  use iso_c_binding
  implicit none
  integer(c_int), bind(c) :: a = 7
  integer(c_int), bind(c, name='bb') :: b
  integer(c_int) :: c, d(3), big(2000), e
  bind(c) :: c, d
  bind(c, name='large') :: big
  common /cc/ e
  bind(c) :: /cc/
  real(c_double) :: r
  common /plain/ r
end module
subroutine show()
  use m
  implicit none
  print *, a, b, c, d, big(1), big(2000), e, r
end subroutine
program p
  use m
  implicit none
  interface
    subroutine change() bind(c)
    end subroutine
  end interface
  b = 2; c = 3; d = [4, 5, 6]; big = 1; e = 8; r = 1.5
  call change()
  call show()
end program
