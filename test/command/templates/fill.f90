program fill_arrays
  use filled, only: fill_integers
  use pairs, only: pair
  implicit none
  instantiate pair {real, 4}, only: fill_reals => fill
  integer :: i(3) = [1, 2, 3]
  real :: r(3) = [0.5, 1.5, 2.5]
  call fill_integers(i, 10)
  call fill_reals(r, 0.25)
  if (any(i /= [21, 22, 23])) error stop 1
  if (any(abs(r - [1.5, 2.5, 3.5]) > 1e-6)) error stop 2
end program fill_arrays
