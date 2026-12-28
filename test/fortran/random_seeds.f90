! The numbers that follow a seed are those of gfortran, as programs with stored results expect.
program random_seeds
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
  integer :: seed(8), i
  real(real64) :: d(7)
  real(real32) :: f(3)
  call random_seed(size=i)
  print '(i0)', i
  seed = [(8460 + 7919*i, i=0, 7)]
  call random_seed(put=seed)
  call random_number(d)
  call random_number(f)
  call random_seed(get=seed)
  print '(z16.16)', d
  print '(z8.8)', f
  print '(i0)', seed
  seed = 0
  call random_seed(put=seed)
  call random_number(d(1))
  print '(z16.16)', d(1)
end program random_seeds
