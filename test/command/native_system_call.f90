module native_callbacks
  use iso_c_binding, only: c_int
  implicit none
contains
  subroutine callback(value, answer) bind(c)
    integer(c_int), value :: value
    integer(c_int), intent(out) :: answer
    answer = 3*value + 1
  end subroutine callback
end module native_callbacks

program direct
  use iso_c_binding, only: c_funloc, c_f_procpointer, c_null_funptr, c_int
  use iso_fortran_env, only: int64
  use native_callbacks, only: callback
  implicit none
  integer(int64) :: result
  integer(c_int) :: answer
  procedure(callback), pointer :: invoke
  external :: fortrt_system_call
  call fortrt_system_call(14_int64, 1_int64, 0_int64, 0_int64, 0_int64, 0_int64, 0_int64, result)
  if (result <= 0_int64) stop 1
  call c_f_procpointer(c_funloc(callback), invoke)
  call invoke(7_c_int, answer)
  if (answer /= 22_c_int) stop 2
  call c_f_procpointer(c_null_funptr, invoke)
  if (associated(invoke)) stop 3
  print '(a)', 'Native system call and callback passed'
end program
