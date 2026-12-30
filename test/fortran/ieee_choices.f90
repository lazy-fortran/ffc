! Kinds chosen while the program runs, flags of numbers with more digits than the processor has, a generic name of the module with
! a procedure of the program, and the signs of zero of functions of degrees. The expected
! output is that of gfortran without -std=f2018, which knows no functions of degrees
module own_inquiry
  implicit none
  interface ieee_support_sqrt
    module procedure is_seven
  end interface ieee_support_sqrt
contains
  logical function is_seven(x, n)
    real, intent(in) :: x(:)
    integer, intent(in) :: n
    is_seven = n == 7 .and. size(x) == 3
  end function is_seven
end module own_inquiry
program ieee_choices
  use, intrinsic :: ieee_arithmetic
  use own_inquiry
  implicit none
  integer :: digits, i
  real(16), volatile :: x
  real(10), volatile :: y
  real(8), volatile :: angle(8)
  real(16) :: a, b, c
  real :: three(3)
  do i = 1, 5
    digits = 9*i - 5
    print *, digits, ieee_selected_real_kind(digits), ieee_selected_real_kind(r=100*digits), ieee_selected_real_kind(digits, 10, i + 1)
  end do
  call ieee_set_flag(ieee_all, .false.)
  x = -1
  x = sqrt(x)
  call show()
  x = huge(x)
  x = x*x
  call show()
  x = 0
  x = 1/x
  call show()
  x = tiny(x)
  x = x/10
  call show()
  x = 3
  x = x*x + 1
  call show()
  x = x/3
  call show()
  y = tiny(y)
  y = y/16
  call show()
  y = y/7
  call show()
  x = 0.1_16
  angle(1) = x
  call show()
  a = 2.0_16**8192
  b = a
  c = -2.0_16**16383
  print *, ieee_fma(a, b, c) == 2.0_16**16383
  a = 1.5_16
  b = 2.0_16**(-9000)
  print *, ieee_fma(a, b, -b) == b/2
  three = 1
  print *, ieee_support_sqrt(three, 7), ieee_support_sqrt(three, 3), ieee_support_sqrt(three), ieee_support_sqrt(x=1.0)
  angle = [180, -180, 540, 360, 90, -90, 270, -270]
  do i = 1, 8
    print '(12f5.1)', sind(angle(i)), cosd(angle(i)), tand(angle(i)), sind(real(angle(i))), tand(real(angle(i))), &
      real(sind(real(angle(i), 16))), real(tand(real(angle(i), 16)))
  end do
contains
  subroutine show()
    logical :: flags(5)
    call ieee_get_flag(ieee_all, flags)
    print *, flags
    call ieee_set_flag(ieee_all, .false.)
  end subroutine show
end program ieee_choices
