! The terms of a sum of real numbers come from several rounds at once, and the order of the additions stays
module ordered_sums
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  function averaged(x, w, first, last, start) result(s)
    real(dp), intent(in) :: x(:), w(:), start
    integer, intent(in) :: first, last
    real(dp) :: s
    integer :: i
    s = start
    do i = first, last
      s = s + w(i)*exp(-x(i)*x(i))/sqrt(1 + x(i))
    end do
  end function averaged
  subroutine both(x, w, first, last, s, t)
    real(dp), intent(in) :: x(:), w(:)
    integer, intent(in) :: first, last
    real(dp), intent(inout) :: s, t
    integer :: i
    do i = first, last
      s = s + x(i)/(1 + w(i)) - 1/(2 + x(i)*x(i))
      t = 1/(3 + x(i)) + t
    end do
  end subroutine both
end module ordered_sums
program sums_in_order
  use ordered_sums
  implicit none
  integer, parameter :: n = 101
  real(dp) :: x(n), w(n), s, t, u, v, one
  integer :: first, last, i
  integer, volatile :: now
  do i = 1, n
    x(i) = modulo(i*0.61803398875_dp, 1.0_dp)*10.0_dp**modulo(i, 7)
    w(i) = 1/(i + 0.3_dp)
  end do
  do first = 1, 4
    do last = first - 1, n
      s = averaged(x, w, first, last, 0.1_dp)
      one = 0.1_dp
      do i = first, last
        now = i
        one = averaged(x, w, now, now, one)
      end do
      if (s /= one) error stop 'averaged'
      s = 1; t = 1.0e3_dp
      call both(x, w, first, last, s, t)
      u = 1; v = 1.0e3_dp
      do i = first, last
        now = i
        call both(x, w, now, now, u, v)
      end do
      if (s /= u .or. t /= v) then
        print *, first, last, s, u, t, v
        error stop 'both'
      end if
    end do
  end do
  print '(a)', 'fine'
end program sums_in_order
