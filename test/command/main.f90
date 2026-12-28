program main
  use numbers, only: powers, by_c
  use spline, only: order
  use field, only: evaluate
  implicit none
  integer :: k, i
  call evaluate(k)
  print *, order, k
  print *, by_c(20, 0.5d0)
  call powers(1.2345678901d0, 12)
  !$ i = 3
  !$ print *, 'a line for OpenMP', i
  stop 3
end program main
