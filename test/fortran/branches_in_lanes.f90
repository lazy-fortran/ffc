! Loops with branches do several rounds at once. Each result is compared with the same rounds done one by one: next_round hides from
! the compiler which one follows.
module loops_with_branches
  implicit none
  integer, parameter :: dp = kind(1d0), n = 203
  integer :: failures = 0
contains
  subroutine check(name, a, b)
    character(len=*), intent(in) :: name
    real(dp), intent(in) :: a(:), b(:)
    if (all(a == b)) return
    failures = failures + 1
    print *, name, ' differs at', findloc(a /= b, .true.)
  end subroutine check

  subroutine either_way(x, y, first, last)
    real(dp), intent(in) :: x(:)
    real(dp), intent(inout) :: y(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      if (x(i) > 1) then
        y(i) = 2*x(i)
      else
        y(i) = 3 - x(i)
      end if
    end do
  end subroutine either_way

  subroutine some_rounds(x, y, first, last)
    real(dp), intent(in) :: x(:)
    real(dp), intent(inout) :: y(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      if (x(i) > 0.5_dp) y(i) = (x(i)*x(i) + 3*x(i) - 1)*(x(i) - 2)*(x(i) + 4) - x(i)**3
    end do
  end subroutine some_rounds

  subroutine stored_before(x, y, first, last)
    real(dp), intent(in) :: x(:)
    real(dp), intent(inout) :: y(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      y(i) = -1
      if (x(i) > 1 .and. x(i) < 2) y(i) = x(i)
    end do
  end subroutine stored_before

  subroutine nested(x, y, z, first, last)
    real(dp), intent(in) :: x(:)
    real(dp), intent(inout) :: y(:), z(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      if (x(i) > 1) then
        y(i) = x(i) + 1
        if (x(i) > 2) then
          z(i) = x(i)*(x(i) - 1)*(x(i) + 3)*(x(i) - 7)
        else
          y(i) = x(i) - 1
        end if
      else if (x(i) < 0.25_dp) then
        z(i) = 5*x(i)
      else
        z(i) = 0
        y(i) = 4*x(i) + z(i)
      end if
    end do
  end subroutine nested

  subroutine several_ways(x, y, first, last)
    real(dp), intent(in) :: x(:)
    real(dp), intent(inout) :: y(:)
    integer, intent(in) :: first, last
    integer :: i
    real(dp) :: a, b
    do i = first, last
      a = x(i)
      b = 1
      if (x(i) > 2) then
        a = 2
      else if (x(i) < 1) then
        a = 1 - x(i)
        b = 7
      end if
      if (a > 0.5_dp .or. b > 2) b = b + a
      y(i) = max(a, min(b, x(i)))
    end do
  end subroutine several_ways

  subroutine whole_numbers(k, m, first, last)
    integer, intent(in) :: k(:)
    integer, intent(inout) :: m(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      if (iand(k(i), 3) == 1) then
        m(i) = k(i)*3
      else if (k(i) > 100) then
        m(i) = m(i) - k(i)
      end if
    end do
  end subroutine whole_numbers

  subroutine mixed_kinds(x, s, m, first, last)
    real(dp), intent(in) :: x(:)
    real, intent(inout) :: s(:)
    integer, intent(inout) :: m(:)
    integer, intent(in) :: first, last
    integer :: i
    do i = first, last
      if (x(i) >= 1.5_dp) then
        s(i) = real(x(i))*2 + 1
        m(i) = m(i) + 1
      end if
    end do
  end subroutine mixed_kinds

  ! The places of both arrays can overlap: then the order of the rounds counts
  subroutine shifted(y, first, last, d)
    real(dp), intent(inout) :: y(:)
    integer, intent(in) :: first, last, d
    integer :: i
    do i = first, last
      if (y(i) > 1) then
        y(i + d) = y(i) - 0.75_dp
      else
        y(i) = y(i) + 0.125_dp
      end if
    end do
  end subroutine shifted

  function count_of(x, first, last) result(count)
    real(dp), intent(in) :: x(:)
    integer, intent(in) :: first, last
    integer :: count, i
    count = 0
    do i = first, last
      if (x(i) > 1) count = count + 1
      if (x(i) > 2) count = count + 2
    end do
  end function count_of
end module loops_with_branches

program branches_in_lanes
  use loops_with_branches
  implicit none
  real(dp) :: x(n), y(n), z(n), u(n), w(n)
  real :: s(n), t(n)
  integer :: k(n), m(n), l(n), i, d, first, last, total
  integer, volatile :: next_round
  do i = 1, n
    x(i) = modulo(i*0.7315_dp, 3.0_dp)
    k(i) = modulo(i*7919, 211)
  end do
  x(17) = 1
  x(50) = 2
  do first = 1, 4
    do last = first + 2, n, 25
      y = x; u = x; z = 1; w = 1
      call either_way(x, y, first, last)
      do i = first, last
        next_round = i
        call either_way(x, u, next_round, next_round)
      end do
      call check('either_way', y, u)
      call some_rounds(x, y, first, last)
      do i = first, last
        next_round = i
        call some_rounds(x, u, next_round, next_round)
      end do
      call check('some_rounds', y, u)
      call stored_before(x, y, first, last)
      do i = first, last
        next_round = i
        call stored_before(x, u, next_round, next_round)
      end do
      call check('stored_before', y, u)
      call nested(x, y, z, first, last)
      do i = first, last
        next_round = i
        call nested(x, u, w, next_round, next_round)
      end do
      call check('nested', y, u)
      call check('nested, z', z, w)
      call several_ways(x, y, first, last)
      do i = first, last
        next_round = i
        call several_ways(x, u, next_round, next_round)
      end do
      call check('several_ways', y, u)
      m = 7; l = 7
      call whole_numbers(k, m, first, last)
      do i = first, last
        next_round = i
        call whole_numbers(k, l, next_round, next_round)
      end do
      call check('whole_numbers', real(m, dp), real(l, dp))
      s = 0; t = 0
      call mixed_kinds(x, s, m, first, last)
      do i = first, last
        next_round = i
        call mixed_kinds(x, t, l, next_round, next_round)
      end do
      call check('mixed_kinds', real(s, dp), real(t, dp))
      call check('mixed_kinds, m', real(m, dp), real(l, dp))
      do d = 0, 5
        y = x; u = x
        call shifted(y, first, last - 5, d)
        do i = first, last - 5
          next_round = i
          call shifted(u, next_round, next_round, d)
        end do
        call check('shifted', y, u)
      end do
      total = 0
      do i = first, last
        next_round = i
        total = total + count_of(x, next_round, next_round)
      end do
      if (total /= count_of(x, first, last)) then
        failures = failures + 1
        print *, 'count_of differs'
      end if
    end do
  end do
  if (failures > 0) error stop 1
  print '(a)', 'fine'
end program branches_in_lanes
