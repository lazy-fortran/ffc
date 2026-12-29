! Loops with many operations and few rounds: the last rounds are done under a mask, and what stands behind the array must stay as it
! is. The numbers need fewer bits than their type, in the middle of wide ones and with sign
module colours
  use, intrinsic :: iso_fortran_env, only: int8, int16, int32, int64
  implicit none
  integer(int64), parameter :: low = int(z'00FF00FF', int64), half = int(z'00800080', int64)
contains
  pure subroutine blend(n, d, s, k)
    integer, intent(in) :: n, k
    integer(int32), intent(inout) :: d(n)
    integer(int32), intent(in) :: s(n)
    integer(int64) :: a, b, m
    integer :: i
    do i = 1, n
      m = 255 - iand(ishft(s(i), -24), 255)*k/255
      a = iand(int(d(i), int64), low)*m + half
      b = iand(ishft(int(d(i), int64), -8), low)*m + half
      a = iand(ishft(a + iand(ishft(a, -8), low), -8), low) + iand(int(s(i), int64), low)
      b = iand(ishft(b + iand(ishft(b, -8), low), -8), low)
      d(i) = ior(int(a, int32), ishft(int(b, int32), 8))
    end do
  end subroutine blend

  pure subroutine choose(n, d, s, t)                 ! a comparison looks at all bits of what others only need in part
    integer, intent(in) :: n
    integer(int32), intent(inout) :: d(n)
    integer(int32), intent(in) :: s(n), t(n)
    integer :: i, x, y
    do i = 1, n
      x = iand(s(i), 255)*iand(t(i), 255)
      y = shifta(s(i), 20) + shifta(t(i), 24)
      d(i) = merge(iand(x, 4095) + ishft(y, 3), ieor(ieor(x, y), d(i)), iand(x, 255) > iand(y, 127) .and. y < 100)
    end do
  end subroutine choose

  pure subroutine long_and_short(n, d, s, t)         ! lanes of 8 and 4 bytes, so two masks
    integer, intent(in) :: n
    integer(int64), intent(inout) :: d(n)
    integer(int32), intent(in) :: s(n), t(n)
    integer :: i
    do i = 1, n
      d(i) = d(i) + ishft(int(s(i), int64), 9) - iand(int(t(i), int64), 65535_int64)*3 + int(ieor(s(i), t(i)), int64) - &
             ishft(int(iand(t(i), 4095), int64), 21)
    end do
  end subroutine long_and_short

  pure subroutine within_types(n, d, s)              ! the short types cut their numbers
    integer, intent(in) :: n
    integer(int32), intent(inout) :: d(n)
    integer(int32), intent(in) :: s(n)
    integer :: i
    do i = 1, n
      d(i) = int(int(iand(s(i), 65535) - 32768, int16), int32)*3 + int(int(iand(ishft(s(i), -5), 255) - 128, int8), int32) + &
             shifta(d(i), 7) + iand(d(i), 127)
    end do
  end subroutine within_types
end module colours

program loops_of_colours
  use colours, only: blend, choose, long_and_short, within_types
  use, intrinsic :: iso_fortran_env, only: int32, int64
  implicit none
  integer, parameter :: most = 40
  integer(int32) :: s(most), t(most), d(most), e(most), f(most)
  integer(int64) :: g(most), sums(4)
  integer :: i, n, from
  do i = 1, most
    s(i) = ieor(i*19088743, ishft(i, 27))
    t(i) = ieor(i*1431655, ishft(i*37, 21))
  end do
  do n = 0, 20
    do from = 1, 3
      do i = 1, most
        d(i) = ieor(s(i), 1234567*i)
        g(i) = int(d(i), int64)*65537
      end do
      e = d
      f = d
      call blend(n, d(from:from + n - 1), s, 255 - n)
      call choose(n, e(from:from + n - 1), s, t)
      call long_and_short(n, g(from:from + n - 1), s, t)
      call within_types(n, f(from:from + n - 1), t)
      sums = 0
      do i = 1, most
        sums(1) = ieor(ishftc(sums(1), 7), int(d(i), int64))
        sums(2) = ieor(ishftc(sums(2), 7), int(e(i), int64))
        sums(3) = ieor(ishftc(sums(3), 7), g(i))
        sums(4) = ieor(ishftc(sums(4), 7), int(f(i), int64))
      end do
      print *, n, from, sums
    end do
  end do
end program loops_of_colours
