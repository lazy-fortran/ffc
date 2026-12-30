! Sine and cosine of the same number, which one call can give together: in either order, in two branches, with one of them needed
! only behind another call, for both kinds. The functions of a single number, called apart, give the numbers to compare with
module apart
  implicit none
  integer, parameter :: sp = kind(1.0), dp = kind(1d0)
contains
  recursive function sine(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = sin(x)
  end function sine

  recursive function cosine(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = cos(x)
  end function cosine

  subroutine turn(x, y, angle)                       ! first the cosine
    real(dp), intent(inout) :: x, y
    real(dp), intent(in) :: angle
    real(dp) :: old
    old = x
    x = cos(angle)*x - sin(angle)*y
    y = sin(angle)*old + cos(angle)*y
  end subroutine turn

  function in_branches(x, k) result(y)
    real(dp), intent(in) :: x
    integer, intent(in) :: k
    real(dp) :: y
    if (k == 1) then
      y = sin(x)
    else if (k == 2) then
      y = cos(x)
    else
      y = sin(x) - 2*cos(x)
    end if
    if (k > 2) y = y + cos(x)
  end function in_branches

  function with_other(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: y
    y = sin(x)
    y = exp(y) + cos(x)
  end function with_other
end module apart

program sine_and_cosine
  use apart
  implicit none
  real(dp) :: angle, x, y, s, c
  real(sp) :: a, u, v
  integer :: i, k, wrong
  wrong = 0
  do i = -40, 40
    angle = 0.37_dp*i
    s = sine(angle)
    c = cosine(angle)
    x = 3
    y = 5
    call turn(x, y, angle)
    call check(abs(x - (3*c - 5*s)) < 1e-14_dp .and. abs(y - (3*s + 5*c)) < 1e-14_dp)
    call check(abs(in_branches(angle, 1) - s) < 1e-15_dp)
    call check(abs(in_branches(angle, 2) - c) < 1e-15_dp)
    call check(abs(in_branches(angle, 3) - (s - c)) < 1e-15_dp)
    call check(abs(with_other(angle) - (exp(s) + c)) < 1e-14_dp)
    a = real(angle, sp)
    u = cos(a)
    v = sin(a)
    call check(abs(u - c) < 1e-6 .and. abs(v - s) < 1e-6)
    k = i
    call check(abs(sin(angle)*cos(angle) - s*c) < 1e-15_dp .and. k == i)
  end do
  print '(a, i0, a)', 'sine and cosine: ', wrong, ' wrong'
contains
  subroutine check(is_right)
    logical, intent(in) :: is_right
    if (.not. is_right) wrong = wrong + 1
  end subroutine check
end program sine_and_cosine
