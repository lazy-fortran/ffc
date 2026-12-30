! Loops of a few rounds with branches inside are written out round by round: values that go from round to round and through branches,
! cycle, counters that go down, and functions whose arguments do not change in a loop around them
program short_loops
  implicit none
  integer, parameter :: dp = kind(1d0)
  integer :: a(5), i, k, n, total, last
  real(dp) :: weight(3), x, s, t
  n = 5 + command_argument_count()
  a = [3, -1, 4, -1, 5]
  a(n) = 9
  total = 0
  do i = 1, 40
    a(1) = i - 20
    total = total + 3*signed_sum(a) + largest_place(a)
  end do
  print '(a, i0)', 'sums and places: ', total
  last = 0
  do k = 8, 2, -2
    if (mod(k, 4) == 0) cycle
    if (a(k/2) > 0) then
      last = last + k
    else
      last = last - 100*k
    end if
  end do
  print '(a, i0, 1x, i0)', 'downwards: ', last, k
  weight = [1.0_dp, 2.0_dp, 4.0_dp]
  weight(n - 4) = 0.5_dp
  s = 0
  do i = 1, 100
    x = 0.01_dp*i
    call add_parts(x, weight, t)
    s = s + t
  end do
  print '(a, f12.6)', 'functions in front of loops: ', s
contains
  integer function signed_sum(a)
    integer, intent(in) :: a(5)
    integer :: i, sign_now
    signed_sum = 0
    sign_now = 1
    do i = 1, 5
      if (a(i) < 0) then
        sign_now = -sign_now
        cycle
      end if
      signed_sum = signed_sum + sign_now*a(i)*i
    end do
  end function signed_sum

  integer function largest_place(a)
    integer, intent(in) :: a(5)
    integer :: i
    largest_place = 1
    do i = 2, 5
      if (a(i) > a(largest_place)) largest_place = i
    end do
  end function largest_place

  subroutine add_parts(x, weight, t)                 ! log(weight) and sqrt(weight) are the same for each x
    real(dp), intent(in) :: x, weight(:)
    real(dp), intent(out) :: t
    integer :: k
    t = 0
    do k = 1, size(weight)
      if (x < 0.1_dp*k) then
        t = t + x*log(weight(k))
      else
        t = t - exp(-x)*sqrt(weight(k))**1.5_dp
      end if
    end do
  end subroutine add_parts
end program short_loops
