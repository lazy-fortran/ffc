program use_bodies
  use bodies, only: over, half, count_call, calls, prime, set_point, size_of_point, point, greet
  use bodies, only: with_hidden, first, mean, blend => over
  use, intrinsic :: iso_fortran_env, only: int32
  implicit none
  integer(int32) :: a(100), b(100)
  real :: r(40)
  integer :: i
  type(point) :: p
  procedure(over), pointer :: way
  do i = 1, 100
    a(i) = ishft(i, 24) + i
    b(i) = 3*i
  end do
  do i = 1, 100
    b(i) = over(a(i), b(i))
  end do
  print *, sum(b), blend(1, 2)
  r = [(real(i), i=1, 40)]
  r = half(r)
  print *, sum(r)
  do i = 1, 5
    call count_call()
  end do
  print *, calls, prime(3), with_hidden(4), with_hidden(5)
  call set_point(p, 3, 4)
  print *, size_of_point(p), greet("you"), first(3), first(0)
  way => over
  print *, way(5, 6), mean(3, 5), mean(1.0, 2.0)
end program use_bodies
