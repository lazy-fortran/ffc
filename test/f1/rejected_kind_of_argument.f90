program p
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  call s(1)
contains
  subroutine s(n)
    integer(int64), intent(in) :: n
  end subroutine s
end program p
