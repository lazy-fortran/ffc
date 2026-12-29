! Locals that are held in registers over a whole procedure: a call at the end of a loop destroys the
! registers, and the next round must read the present value from the frame, not a stale register.
program locals_in_registers
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer :: acc
  acc = 0
  call run(acc)
  print *, acc
contains
  subroutine run(acc)
    integer, intent(inout) :: acc
    integer :: i
    integer(int64) :: x
    x = 7_int64
    do i = 1, 100
      acc = acc + int(x)
      acc = acc + int(x)
      acc = acc + int(x)
      if (mod(i, 3) == 0) call clobber()
    end do
  end subroutine run
  subroutine clobber()                              ! uses all six registers of the value stack
    integer :: a, b, c, d, e, f, g
    a = 1; b = 2; c = 3; d = 4; e = 5; f = 6
    g = a + b + c + d + e + f
    if (g == 0) print *, g
  end subroutine clobber
end program locals_in_registers
