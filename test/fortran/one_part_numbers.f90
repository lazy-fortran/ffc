! Products, sums and quotients with complex numbers that have only one part
program one_part_numbers
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  complex(dp), parameter :: i_unit = (0, 1)
  complex(dp) :: z, e(10)
  real(dp) :: r
  integer :: k
  z = (3, -2)
  r = 4
  k = -2
  e(1) = z/cmplx(0.0_dp, r, dp)
  e(2) = z/cmplx(r, 0.0_dp, dp)
  e(3) = z/cmplx(0, k, dp)
  e(4) = z/(i_unit*r)
  e(5) = z/i_unit
  e(6) = z*cmplx(0.0_dp, r, dp)
  e(7) = z + cmplx(0.0_dp, r, dp)
  e(8) = cmplx(r, kind=dp)*z
  e(9) = z/cmplx(r, kind=dp)
  e(10) = r/cmplx(0.0_dp, r, dp)
  if (any(abs(e - &
                  [(-0.5_dp, -0.75_dp), (0.75_dp, -0.5_dp), (1.0_dp, 1.5_dp), (-0.5_dp, -0.75_dp), (-2.0_dp, -3.0_dp), &
                   (8.0_dp, 12.0_dp), (3.0_dp, 2.0_dp), (12.0_dp, -8.0_dp), (0.75_dp, -0.5_dp), &
                   (0.0_dp, -1.0_dp)]) > 0)) error stop 1
  e(1) = z/(0.0_dp, 0.0_dp)                          ! no part is the only one: not a number, as with a variable
  if (real(e(1)) <= 0 .or. real(e(1)) >= 0 .or. aimag(e(1)) <= 0 .or. aimag(e(1)) >= 0) error stop 2
end program one_part_numbers
