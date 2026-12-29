! minval and maxval raise the flag for invalid operations only if there is NaN, and know infinity, NaN and arrays without elements
program reductions_and_flags
  use, intrinsic :: ieee_arithmetic, only: ieee_get_flag, ieee_set_flag, ieee_invalid, ieee_value, ieee_quiet_nan, &
                                           ieee_positive_inf
  implicit none
  real(8) :: a(4) = [4, 2, 3, 5], b(2, 2), none(0), nan, infinite, line(2)
  real(4) :: short(3) = [2, 1, 3]
  real(16) :: wide(3) = [4, 2, 3]
  b = reshape(a, [2, 2])
  print *, minval(a), maxval(a), minval(a, a > 2), minval(none), maxval(none)
  call show('reals of kind 8')
  print *, minval(short), maxval(short), minval(wide), maxval(-wide)
  call show('other kinds')
  line = minval(b, 1)
  print *, line
  line = maxval(b, 2, b > 2)
  print *, line
  call show('along a dimension')
  nan = ieee_value(nan, ieee_quiet_nan)
  infinite = ieee_value(nan, ieee_positive_inf)
  print *, minval([infinite, infinite]), maxval([infinite, 1d0]), maxval([-infinite, -infinite]), minval([1d0, -infinite])
  print *, minval([nan, nan]), maxval([nan, 1d0, 2d0]), minval([infinite, nan]), maxval([nan, -infinite])
  print *, minval([nan, 1d0], [.true., .false.]), maxval([nan, 1d0], [.false., .false.])
  call show('NaN')
contains
  subroutine show(title)
    character(len=*), intent(in) :: title
    logical :: is_invalid
    call ieee_get_flag(ieee_invalid, is_invalid)
    print *, title, is_invalid
    call ieee_set_flag(ieee_invalid, .false.)
  end subroutine show
end program reductions_and_flags
