program main
  use numbers, only: powers, by_c
  use spline, only: order
  use field, only: evaluate
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  integer :: k, i = 5
  call evaluate(k)
  print *, order, k
  print *, by_c(20, 0.5d0)
  call powers(1.2345678901d0, 12)
  !$ i = 3
  !$ print *, 'a line for OpenMP', i
  call show(7_c_int)
  stop 3

contains

  subroutine show(n) bind(c)                         ! has no name for C
    integer(c_int), value :: n
    print *, n, i
  end subroutine show
end program main
