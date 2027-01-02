! Loops of every short length whose last rounds are done together with a mask: each element is set, the one behind stays
program rest_of_lanes
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer, parameter :: most = 40
  integer :: small(0:most + 1), n, i, wrong
  integer(int64) :: large(0:most + 1)
  wrong = 0
  do n = 0, most
    small = -7
    large = -7
    call fill_small(small(1), 0_int64, int(n, int64))
    call fill_large(large(1), n)
    do i = 0, most + 1
      if (small(i) /= expected(i, n)) wrong = wrong + 1
      if (large(i) /= 5*int(expected(i, n), int64)) then
        if (i >= 1 .and. i <= n .or. large(i) /= -7) wrong = wrong + 1
      end if
    end do
    print '(3(i0,1x))', n, sum(small), sum(large)
  end do
  print '(a,i0)', 'wrong: ', wrong

contains

  pure integer function expected(i, n)
    integer, intent(in) :: i, n
    expected = -7
    if (i < 1 .or. i > n) return
    expected = 3*i
    if (mod(i, 2) == 0) expected = 2*i
  end function expected

  subroutine fill_small(a, first, count)
    integer, intent(inout) :: a(*)
    integer(int64), value :: first, count
    integer(int64) :: at
    integer :: i
    if (count < 1) return
    at = first
    do
      i = 1 + int(at)
      if (mod(i, 2) == 0) then
        a(i) = i*2
      else
        a(i) = i*3
      end if
      at = at + 1
      if (at > first + count - 1) exit
    end do
  end subroutine fill_small

  subroutine fill_large(a, count)
    integer(int64), intent(inout) :: a(*)
    integer, intent(in) :: count
    integer(int64) :: i
    do i = 1, count
      if (iand(i, 1_int64) == 0) then
        a(i) = (i*2 + i*8)
      else
        a(i) = (i*3 + i*12)
      end if
    end do
  end subroutine fill_large
end program rest_of_lanes
