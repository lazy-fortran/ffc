! Equal operations side by side, which the optimiser does two at a time, and places where the order or a single result counts
module equal_operations
  implicit none
  integer, parameter :: dp = kind(1d0)
  type :: state
    real(dp) :: a, b, c
  end type state
contains
  subroutine products(z, w, n, total)
    complex(dp), intent(inout) :: z(*)
    complex(dp), intent(in) :: w(*)
    integer, intent(in) :: n
    complex(dp), intent(out) :: total
    integer :: i
    total = 0
    do i = 1, n/2
      z(i) = z(i)*w(i) + z(n + 1 - i)
      z(n + 1 - i) = conjg(z(n + 1 - i))*w(i) - z(i)/w(i)
      total = total + z(i)
    end do
  end subroutine products

  recursive subroutine step(s, f)                    ! quotients and roots, also needed alone
    type(state), intent(inout) :: s(*)
    real(dp), intent(in) :: f
    real(dp) :: p, q
    p = s(1)%a/s(1)%b
    q = s(2)%b/s(2)%c
    s(3)%a = p*f - s(4)%a
    s(3)%b = q*f - s(4)%b
    s(3)%c = sqrt(p) - sqrt(q)
    s(4)%c = s(4)%c + p/q
    s(4)%b = s(4)%b*q/p
  end subroutine step

  recursive subroutine crossed(x, y)                 ! difference below, sum above, and the other way round
    real(dp), intent(in) :: x(4)
    real(dp), intent(out) :: y(4)
    y(1) = x(1)*x(3) - x(2)*x(4)
    y(2) = x(1)*x(4) + x(2)*x(3)
    y(3) = x(2)*x(3) + x(1)
    y(4) = x(1)*x(4) - x(2)
  end subroutine crossed

  recursive subroutine functions(a, b, x, y)
    real(dp), intent(in) :: a, b
    real(dp), intent(out) :: x, y
    x = cos(a) + 0.1_dp*cos(3*a) + cos(a)
    y = exp(a)*exp(-b) + sin(b)*sin(2*a) + cos(b)
  end subroutine functions

  recursive subroutine chain(p, q)                   ! the same memory may stand behind both
    real(dp), pointer, contiguous, intent(in) :: p(:), q(:)
    p(1) = q(1)*2
    p(2) = q(2)*2
    p(3) = p(1) + 1
    p(4) = q(3) + 1
  end subroutine chain

  recursive subroutine exchange(p, q)                ! p and q may be the same object
    type(state), target, intent(inout) :: p, q
    p%a = q%b*2 + 1
    p%b = q%a*2 + 1
  end subroutine exchange

  recursive subroutine keep(p, q)
    type(state), target, intent(inout) :: p, q
    p%c = q%c
  end subroutine keep

  recursive subroutine twice(p)                      ! the second store to the same place wins
    real(dp), intent(inout) :: p(3)
    real(dp) :: old
    p(1) = p(1)*3
    p(2) = p(2)*3
    old = p(2)
    p(2) = p(1) + 5
    p(3) = old + 5
  end subroutine twice
end module equal_operations

program main
  use equal_operations
  implicit none
  complex(dp) :: z(8), w(8), total
  type(state) :: s(4)
  real(dp) :: x, y, v(4), t(3)
  real(dp), target :: u(7)
  real(dp), pointer, contiguous :: p(:), q(:)
  real(dp), volatile :: one = 1
  procedure(exchange), pointer :: change             ! known only at run time, so the main program gets no copy of it
  integer :: i, k
  do i = 1, 8
    z(i) = cmplx(i, 0.5_dp*i, dp)
    w(i) = cmplx(2 - i, i*i, dp)
  end do
  do i = 1, 4
    s(i) = state(i, 2*i, 3*i)
  end do
  call products(z, w, 8, total)
  print '(4es25.16e3)', z, total
  call step(s, 1.5_dp)
  print '(3es25.16e3)', s
  call crossed([2.0_dp, 3.0_dp, 5.0_dp, 7.0_dp], v)
  if (any(v /= [-11, 29, 17, 11])) error stop 'crossed'
  call functions(0.3_dp, 0.7_dp, x, y)
  print '(2f16.12)', x, y                            ! the last digits depend on the library
  do k = 1, 3                                        ! q behind p, at the same place and in front of it
    u = [3, 1, 4, 1, 5, 9, 2]
    p => u(2:5)
    q => u(4 - k:6 - k)
    call chain(p, q)
    print '(7f8.1)', u
    if (k == 3 .and. any(u /= [3, 6, 12, 7, 13, 9, 2])) error stop 'chain'
  end do
  change => exchange
  if (command_argument_count() > 0) change => keep
  call change(s(1), s(2))
  if (s(1)%a /= 9 .or. s(1)%b /= 5) error stop 'exchange'
  call change(s(1), s(1))
  if (s(1)%a /= 11 .or. s(1)%b /= 23) error stop 'exchange of one object'
  t = [1, 2, 3]*one
  call twice(t)
  if (any(t /= [3, 8, 11])) error stop 'twice'
end program main
