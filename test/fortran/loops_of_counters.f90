! Loops that calculate with their counters: with one that grows by 1, 3 or -2, multiplied with itself, converted, stored and compared.
! The same numbers come from a function that no loop can take in, for each number of rounds up to 40
module by_hand
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  recursive function number(i, k, kind_of) result(n)
    integer, intent(in) :: i, k, kind_of
    integer :: n
    select case (kind_of)
    case (1)
      n = i*i - k
    case (2)
      n = -(3*i + k)
    case (3)
      n = merge(i, k, i < k)
    case default
      n = abs(i - k)
    end select
  end function number
end module by_hand

program loops_of_counters
  use by_hand
  implicit none
  integer :: a(100), b(100), c(100), d(100), i, n, k, wrong, total
  integer(selected_int_kind(18)) :: long(100)
  real(dp) :: x(100), y(100)
  real :: z(100)
  wrong = 0
  do n = 0, 40
    k = 17 - n
    a = 0; b = 0; c = 0; d = 0; long = 0; x = 0; y = 0; z = 0
    do i = 1, n
      a(i) = i*i - k
      b(i) = -(3*i + k)
    end do
    do i = 1, n
      c(i) = merge(i, k, i < k)
      d(i) = abs(i - k)
    end do
    do i = 1, n
      x(i) = sqrt(real(i*i, dp))/(i + 1)
      y(i) = 0.5_dp*(2*i - 1) - x(i)
    end do
    do i = 1, n
      z(i) = real(i - k)*0.25
    end do
    do i = 1, n
      long(i) = 7*i + k
    end do
    total = 0
    do i = 1, n
      total = total + i*(i - k)
    end do
    do i = 1, 100
      if (i > n) then
        if (a(i) /= 0 .or. b(i) /= 0 .or. c(i) /= 0 .or. d(i) /= 0 .or. long(i) /= 0) wrong = wrong + 1
        if (abs(x(i)) + abs(y(i)) + abs(z(i)) > 0) wrong = wrong + 1
        cycle
      end if
      if (a(i) /= number(i, k, 1) .or. b(i) /= number(i, k, 2)) wrong = wrong + 1
      if (c(i) /= number(i, k, 3) .or. d(i) /= number(i, k, 4)) wrong = wrong + 1
      if (long(i) /= number(7*i, -k, 4) .and. long(i) /= -number(7*i, -k, 4)) wrong = wrong + 1
      if (abs(z(i)*4 - (i - k)) > 0) wrong = wrong + 1
      if (abs(x(i)*(i + 1) - i) > 1e-14_dp*i .or. abs(y(i) + x(i) - i + 0.5_dp) > 1e-14_dp*i) wrong = wrong + 1
      total = total - (number(i, 0, 1) - k*i)
    end do
    if (total /= 0) wrong = wrong + 1
  end do
  call backwards(wrong)
  if (wrong == 0) print '(a)', 'counters in lanes are right'
  if (wrong /= 0) print '(a, i0)', 'wrong: ', wrong
contains
  subroutine backwards(wrong)
    integer, intent(inout) :: wrong
    integer :: e(100), i, n
    do n = 1, 60
      e = 0
      do i = n, 1, -2
        e(n + 1 - i) = i*5
      end do
      do i = 1, 100
        if (i <= n .and. mod(i, 2) == 1) then
          if (e(i) /= number(5*(n + 1 - i), 0, 4)) wrong = wrong + 1
        else
          if (e(i) /= 0) wrong = wrong + 1
        end if
      end do
    end do
  end subroutine backwards
end program loops_of_counters
