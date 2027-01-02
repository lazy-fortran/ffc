! min and max of integers of all kinds and wide real numbers, and powers with one base
program least_and_greatest_numbers
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64, real64, real128
  implicit none
  integer(int8) :: a(4)
  integer(int16) :: b(4)
  integer(int32) :: c(4)
  integer(int64) :: d(4)
  integer :: i, j
  a = [-127_int8 - 1_int8, 127_int8, -1_int8, 5_int8]
  b = [-32767_int16 - 1_int16, 32767_int16, -1_int16, 300_int16]
  c = [-2147483647, 2147483647, -1, 70000]
  d = [-9223372036854775807_int64, 9223372036854775807_int64, -1_int64, 4294967296_int64]
  do i = 1, 4
    do j = 1, 4
      print *, min(a(i), a(j)), max(a(i), a(j)), min(b(i), b(j)), max(b(i), b(j))
      print *, min(c(i), c(j)), max(c(i), c(j)), min(d(i), d(j)), max(d(i), d(j))
      print *, max(a(i), a(j), a(1 + mod(i + j, 4))), min(d(i), d(j), d(1 + mod(i + j, 4)))
    end do
  end do
  do i = 1, 3
    print '(5f9.3)', max(1.5_real128*i, -2.0_real128), min(1.5_real128*i, 2.0_real128), &
      max(-3.0_real128, 2.0_real128 - i, 0.5_real128), min(4.0_real128/i, 3.0_real128, 2.5_real128), abs(cmplx(3*i, -4*i, real128))
  end do
  do i = 1, 4
    call powers(0.3_real64*i, 1.5_real64, i > 2)
  end do
contains
  subroutine powers(t, l, more)
    real(real64), intent(in) :: t, l
    logical, intent(in) :: more
    real(real64) :: y
    y = t**l
    if (more) y = y + t**(l + 1)
    print '(f20.12)', y + t**(l - 2)
  end subroutine powers
end program least_and_greatest_numbers
