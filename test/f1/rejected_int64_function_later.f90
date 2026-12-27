program p
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer(int64) :: n
  n = f()
contains
  function f() result(r)
    integer(int64) :: r
    r = 1
  end function f
end program p
