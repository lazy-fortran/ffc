program direct
  use iso_fortran_env, only: int64
  implicit none
  integer(int64) :: result
  external :: fortrt_system_call
  call fortrt_system_call(14_int64, 1_int64, 0_int64, 0_int64, 0_int64, 0_int64, 0_int64, result)
  print *, result
end program
