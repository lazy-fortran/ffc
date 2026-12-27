program e
  use, intrinsic :: ieee_arithmetic
  use, intrinsic :: ieee_exceptions
  implicit none
  real :: x, y, a(3)
  double precision :: d
  logical :: l, ll(5)
  type(ieee_round_type) :: r
  type(ieee_class_type) :: c
  type(ieee_flag_type) :: f
  type(ieee_status_type) :: s
  integer :: i
  x = ieee_value(x, ieee_quiet_nan)
  print *, ieee_is_nan(x), ieee_class(x) == ieee_quiet_nan, ieee_is_finite(x)
  y = ieee_value(y, ieee_negative_inf)
  print *, y, ieee_is_finite(y), ieee_class(y) == ieee_negative_inf
  d = ieee_value(d, ieee_positive_denormal)
  c = ieee_class(d)
  print *, c == ieee_positive_subnormal, c /= ieee_positive_normal, d > 0
  print *, ieee_next_after(1.0, 2.0), ieee_logb(10.0), ieee_scalb(1.5, 3)
  print *, ieee_rint(2.5), ieee_rint(-3.7d0), ieee_rem(5.0, 3.0), ieee_rem(-7d0, 2d0), ieee_copy_sign(2.0, -1.0)
  call ieee_get_rounding_mode(r)
  print *, r == ieee_nearest
  call ieee_set_rounding_mode(ieee_up)
  x = 1.0
  y = 3.0
  print *, ieee_rint(2.1)
  d = x/y
  call ieee_set_rounding_mode(ieee_down)
  print *, d > x/y
  call ieee_set_rounding_mode(r)
  call ieee_set_flag(ieee_all, .false.)
  call ieee_get_flag(ieee_all, ll)
  print *, ll
  y = 0
  x = x/y
  call ieee_get_flag(ieee_divide_by_zero, l)
  print *, l, x
  f = ieee_inexact
  call ieee_get_flag(ieee_usual, ll(1:3))
  print *, ll(1:3)
  call ieee_get_status(s)
  call ieee_set_flag(ieee_all, .false.)
  call ieee_set_status(s)
  call ieee_get_flag(ieee_divide_by_zero, l)
  print *, l, ieee_support_datatype(x), ieee_support_nan(), ieee_support_rounding(ieee_up)
  a = [1.0, -2.0, 0.0]
  print *, ieee_is_negative(a), ieee_is_normal(a), ieee_unordered(x, y)
  call ieee_get_halting_mode(ieee_overflow, l)
  print *, l
  print *, ieee_selected_real_kind(10), ieee_support_halting(ieee_overflow)
end program
