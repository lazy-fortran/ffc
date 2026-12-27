! Has to stop with status 2: the number of bytes would not fit into 64 bits
program p
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer(int64), allocatable :: a(:)
  integer(int64) :: n
  n = 2305843009213693953_int64
  allocate (a(n))
  a(5) = 1
end program p
