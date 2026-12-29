! Blocks around 256 bytes and longer, from and to every place in a line of the cache, also where both overlap. The bytes in front
! and behind stay
program long_copies
  use, intrinsic :: iso_fortran_env, only: int8, int64
  implicit none
  integer, parameter :: most = 1100
  integer, parameter :: lengths(12) = [0, 1, 31, 255, 256, 257, 287, 288, 319, 320, 385, 1000]
  integer(int8), allocatable :: a(:), b(:), fresh(:)
  integer(int64) :: sums(3)
  integer :: i, k, from, to, n
  allocate (a(most), b(most), fresh(most))
  do i = 1, most
    fresh(i) = int(mod(i*i + i/7, 251) - 120, int8)
  end do
  do k = 1, size(lengths)
    n = lengths(k)
    sums = 0
    do from = 1, 65, 3
      do to = 1, 65
        b = 7_int8
        b(to:to + n - 1) = fresh(from:from + n - 1)
        call add(sums(1), b)
        a = fresh
        a(to:to + n - 1) = a(from:from + n - 1)
        call add(sums(2), a)
        a = fresh
        a(to:to + n - 1) = 0_int8
        call add(sums(3), a)
      end do
    end do
    print *, n, sums
  end do
  call shift(fresh, 700)
  sums = 0
  call add(sums(1), fresh)
  print *, sums(1)
contains
  subroutine add(total, v)
    integer(int64), intent(inout) :: total
    integer(int8), intent(in) :: v(:)
    integer :: j
    do j = 1, size(v)
      total = iand(total*31 + v(j), int(z'FFFFFFFFFFFF', int64))
    end do
  end subroutine add

  subroutine shift(v, m)                             ! down by a few places
    integer(int8), intent(inout) :: v(:)
    integer, intent(in) :: m
    integer :: d
    do d = 1, 70, 7
      v(1:m) = v(1 + d:m + d)
    end do
  end subroutine shift
end program long_copies
