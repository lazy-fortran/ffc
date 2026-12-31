!$fo language(gnu)
! Functions of the library that depend on the digits of kind 10. A program on ARM64 that asks for 18 digits gets kind 16
program real10_functions
  use, intrinsic :: ieee_arithmetic
  implicit none
  real(10) :: x
  x = 3.0_10
  print *, nearest(x, 1.0) - x == epsilon(x)*2, spacing(x) == epsilon(x)*2, rrspacing(x)
  print *, ieee_next_after(x, 4.0_10) - x == epsilon(x)*2
  print *, ieee_is_nan(ieee_value(x, ieee_quiet_nan)), ieee_value(x, ieee_positive_inf) > huge(x)
  print *, ieee_class(x) == ieee_positive_normal, ieee_class(-tiny(x)/2) == ieee_negative_denormal
  print *, ieee_is_normal(tiny(x)), ieee_is_normal(tiny(x)/2)
end program real10_functions
