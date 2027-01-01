#ifndef __fortos__
! Input and output of the installed programs. Each has one thread, so the C library need not lock for every byte.
subroutine get_byte(byte)
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  integer, intent(out) :: byte
  interface
    function getchar_unlocked() bind(c) result(r)
      import :: c_int
      integer(c_int) :: r
    end function getchar_unlocked
  end interface
  byte = getchar_unlocked()
  if (byte < 0) byte = -1
end subroutine get_byte

subroutine put_byte(byte)
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  integer, intent(in) :: byte
  integer(c_int) :: ignored
  interface
    function putchar_unlocked(c) bind(c) result(r)
      import :: c_int
      integer(c_int), value :: c
      integer(c_int) :: r
    end function putchar_unlocked
  end interface
  ignored = putchar_unlocked(iand(byte, 255))
end subroutine put_byte

subroutine put_error_byte(byte)
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  integer, intent(in) :: byte
  if (byte == 10) then
    write (error_unit, '(a)') ''
  else
    write (error_unit, '(a)', advance='no') achar(byte)
  end if
end subroutine put_error_byte
#endif
