module machine_ffi
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  interface
    subroutine store(address)
      import :: int64
      integer(int64), intent(in) :: address
    end subroutine store
  end interface
end module machine_ffi
program p
  use machine_ffi, only: store
  implicit none
  integer :: i
  i = 1
  call store(i)
end program p
