! Loops with several numbers at once, also several times in a round, for each length: no element too many or too few, and the sums
! have all terms. The expected numbers are sums of arithmetic series
module counted_loops
  implicit none
contains
  subroutine add_scaled(n, a, x, y)
    integer, intent(in) :: n
    real(8), intent(in) :: a, x(n)
    real(8), intent(inout) :: y(n)
    integer :: i
    do i = 1, n
      y(i) = y(i) + a*x(i)
    end do
  end subroutine add_scaled

  subroutine count_up(n, k, x)
    integer, intent(in) :: n
    integer, intent(out) :: k(n)
    real(8), intent(out) :: x(n)
    integer :: i
    do i = 1, n
      k(i) = 3*i + 1
    end do
    do i = 1, n
      x(i) = i
    end do
  end subroutine count_up

  subroutine turn_bits(n, a, b)
    integer, intent(in) :: n
    integer(1), intent(in) :: a(n)
    integer(1), intent(inout) :: b(n)
    integer :: i
    do i = 1, n
      b(i) = ieor(a(i), 17_1)
    end do
  end subroutine turn_bits

  subroutine move_down(n, x)                         ! each round reads what the next one overwrites
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n + 1)
    integer :: i
    do i = 1, n
      x(i) = 2*x(i + 1)
    end do
  end subroutine move_down

  subroutine add_up(n, k, total, all_bits, last)     ! something behind the loop needs the last round
    integer, intent(in) :: n, k(n)
    integer, intent(out) :: total, all_bits, last
    integer :: i
    total = 5
    all_bits = -1
    last = 0
    do i = 1, n
      total = total + k(i)
      all_bits = iand(all_bits, k(i))
      last = 2*k(i)
    end do
  end subroutine add_up

  function total_of(n, k) result(total)
    integer, intent(in) :: n, k(n)
    integer :: total, i
    total = 5
    do i = 1, n
      total = total + k(i)
    end do
  end function total_of

  function sum_of_numbers(first, last) result(total)
    integer, intent(in) :: first, last
    integer :: total, i
    total = 0
    do i = first, last
      total = total + (i + last)
    end do
  end function sum_of_numbers

  function product_of(n, x, y) result(total)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n), y(n)
    real(8) :: total
    integer :: i
    total = 1
    do i = 1, n
      total = total + x(i)*y(i)
    end do
  end function product_of
end module counted_loops

program loops_of_all_lengths
  use counted_loops
  implicit none
  integer, parameter :: most = 150
  integer :: n, i, k(most + 1), total, all_bits, last, wanted
  real(8) :: x(most + 2), y(most + 2)
  integer(1) :: a(most + 1), b(most + 1)
  do n = 0, most
    k = -7
    x = -7
    call count_up(n, k, x)
    if (k(n + 1) /= -7 .or. x(n + 1) /= -7) call fail(n, 'counting goes too far')
    wanted = 5 + 3*(n*(n + 1)/2) + n
    if (total_of(n, k) /= wanted) call fail(n, 'sum')
    if (sum_of_numbers(1, n) /= n*(n + 1)/2 + n*n .or. sum_of_numbers(n, 3*n) /= 5*n*(2*n + 1)) call fail(n, 'sum of the counter')
    call add_up(n, k, total, all_bits, last)
    if (total /= wanted) call fail(n, 'one of several sums')
    if (all_bits /= iall(k(:n))) call fail(n, 'bits of all')
    if (n > 0 .and. last /= 2*(3*n + 1)) call fail(n, 'last round')
    do i = 1, n
      if (x(i) /= i) call fail(n, 'counting')
    end do
    y = 2
    call add_scaled(n, 3d0, x, y)
    do i = 1, n
      if (y(i) /= 2 + 3*i) call fail(n, 'scaled')
    end do
    if (y(n + 1) /= 2) call fail(n, 'scaled goes too far')
    if (product_of(n, x, x) /= 1 + n*(n + 1)*(2*n + 1)/6) call fail(n, 'sum of products')
    x(n + 1) = n + 1
    call move_down(n, x)
    do i = 1, n
      if (x(i) /= 2*(i + 1)) call fail(n, 'moved')
    end do
    do i = 1, most + 1
      a(i) = int(mod(i, 100), 1)
    end do
    b = -7
    call turn_bits(n, a, b)
    do i = 1, n
      if (ieor(b(i), 17_1) /= a(i)) call fail(n, 'bits')
    end do
    if (b(n + 1) /= -7) call fail(n, 'bits go too far')
  end do
  print '(a)', 'all lengths are right'
contains
  subroutine fail(n, text)
    integer, intent(in) :: n
    character(len=*), intent(in) :: text
    print *, n, text
    stop 1
  end subroutine fail
end program loops_of_all_lengths
