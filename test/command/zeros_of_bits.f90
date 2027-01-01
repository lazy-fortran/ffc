! leadz and trailz of each kind against a count bit by bit, for numbers that the compiler knows and for others
program zeros_of_bits
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64
  implicit none
  integer, parameter :: known(6) = [leadz(0_int64), trailz(0_int64), leadz(-1_int8), trailz(64_int16), leadz(1), trailz(0_int8)]
  integer(int64) :: x
  integer :: i, k, wrong
  wrong = count(known /= [64, 64, 0, 6, 31, 8])
  do i = -1, 63
    do k = -1, 63
      x = 0
      if (i >= 0) x = ibset(x, i)
      if (k >= 0) x = ibset(x, k)
      if (mod(i + k, 3) == 0) x = not(x)
      wrong = wrong + count([leadz(x), trailz(x)] /= [first(x, 64), last(x, 64)])
      wrong = wrong + count([leadz(int(ibits(x, 0, 31))), trailz(int(ibits(x, 0, 31)))] /= &
                            [first(ibits(x, 0, 31), 32), last(ibits(x, 0, 31), 32)])
      wrong = wrong + count([leadz(int(ibits(x, 0, 15), int16)), trailz(int(ibits(x, 0, 15), int16))] /= &
                            [first(ibits(x, 0, 15), 16), last(ibits(x, 0, 15), 16)])
      wrong = wrong + count([leadz(int(ibits(x, 0, 7), int8)), trailz(int(ibits(x, 0, 7), int8))] /= &
                            [first(ibits(x, 0, 7), 8), last(ibits(x, 0, 7), 8)])
    end do
  end do
  if (wrong == 0) print '(a)', 'the zeros are right'
  if (wrong > 0) print *, wrong
contains
  integer function first(x, bits)
    integer(int64), intent(in) :: x
    integer, intent(in) :: bits
    do first = 0, bits - 1
      if (btest(x, bits - 1 - first)) return
    end do
  end function first

  integer function last(x, bits)
    integer(int64), intent(in) :: x
    integer, intent(in) :: bits
    do last = 0, bits - 1
      if (btest(x, last)) return
    end do
  end function last
end program zeros_of_bits
