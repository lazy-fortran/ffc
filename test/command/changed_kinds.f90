program changed_kinds                                ! with -freal-4-real-8 and its relatives, and -fno-range-check
  implicit none
  integer(1) :: i = 300
  real :: r
  real(4) :: r4
  double precision :: d
  complex(4) :: z
  r = 1.0/3
  r4 = 1.0_4/3
  d = 1.0d0/3
  z = (1.0, 2.0)*r
  print *, kind(r), kind(r4), kind(d), kind(z), kind(1.0), kind(1.0_4), kind(1d0), kind(1.0_8)
  print *, i, 2147483647 + 2, r, r4, d, z
end program changed_kinds
