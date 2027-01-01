! x*y + z with one rounding or with two, in each form, for single numbers and for lines of them. Tells which one it found.
! With x = 1 + k e and y = 1 - k e, one rounding gives x*y - 1 = -k**2 e**2, two give 0 or a multiple of 2**(-53)
module sums
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  subroutine single_numbers(x, y, z, r)
    real(dp), intent(in) :: x, y, z
    real(dp), intent(out) :: r(4)
    r(1) = x*y - z
    r(2) = z - x*y
    r(3) = x*y + (-z)
    r(4) = (-z) + x*y
  end subroutine single_numbers

  subroutine short_numbers(x, y, z, r)
    real, intent(in) :: x, y, z
    real, intent(out) :: r(4)
    r(1) = x*y - z
    r(2) = z - x*y
    r(3) = x*y + (-z)
    r(4) = (-z) + x*y
  end subroutine short_numbers

  subroutine lines(x, y, z, r)
    real(dp), intent(in) :: x(:), y(:), z(:)
    real(dp), intent(out) :: r(:, :)
    integer :: i
    do i = 1, size(x)
      r(i, 1) = x(i)*y(i) - z(i)
    end do
    do i = 1, size(x)
      r(i, 2) = z(i) - x(i)*y(i)
    end do
    do i = 1, size(x)
      r(i, 3) = x(i)*y(i) + z(i)
    end do
  end subroutine lines

  function chain(a) result(c)                        ! more numbers at once than registers
    real(dp), intent(in) :: a(20)
    real(dp) :: c, b(20)
    integer :: i
    do i = 1, 18
      b(i) = a(i)*a(i + 1) - a(i + 2)
    end do
    b(19:20) = a(19:20)
    c = 0
    do i = 1, 3
      c = c*b(1) + b(2)
      c = c*b(3) - b(4)
      c = b(5) - c*b(6)
      c = c*b(7) + b(8)
      c = c*b(9) + b(10)
      c = c*b(11) - b(12)
      c = b(13) - c*b(14)
      c = c*b(15) + b(16)
      c = c*b(17) + b(18) + b(19)*b(20)
    end do
  end function chain
end module sums

program processors
  use sums
  implicit none
  integer, parameter :: n = 11
  real(dp), volatile :: e = 2d0**(-30)
  real(dp) :: x(n), y(n), z(n), r(4), t(n, 3), a(20), exact(n)
  real :: q(4)
  real, volatile :: f                                ! known only at run time
  integer :: i
  logical :: is_fused
  do i = 1, n
    x(i) = 1 + i*e
    y(i) = 1 - i*e
    z(i) = 1
    exact(i) = -(i*e)**2
  end do
  f = 2.0**(-13)
  call single_numbers(1 + e, 1 - e, 1d0, r)          ! not x(1)*y(1), which lines also needs: a shared product has its own rounding
  is_fused = r(1) < 0
  if (is_fused .and. any(r /= [1, -1, 1, 1]*exact(1))) error stop 'single numbers'
  if (.not. is_fused .and. any(r /= 0)) error stop 'single numbers, two roundings'
  call short_numbers(1 + f, 1 - f, 1.0, q)
  if (is_fused .and. any(q /= [-1, 1, -1, -1]*f**2)) error stop 'short numbers'
  if (.not. is_fused .and. any(q /= 0)) error stop 'short numbers, two roundings'
  call lines(x, y, z, t)
  if (is_fused .and. any(t(:, 1) /= exact)) error stop 'lines, difference'
  if (is_fused .and. any(t(:, 2) /= -exact)) error stop 'lines, negative product'
  if (.not. is_fused .and. any(abs(t(:, 1:2)) > 0 .and. abs(t(:, 1:2)) < 2d0**(-53))) error stop 'lines, two roundings'
  if (any(t(:, 3) /= 2)) error stop 'lines, sum'
  do i = 1, 20
    a(i) = 1 + 1d0/(i + 2)
  end do
  if (abs(chain(a) - reference(a)) > 1d-12) error stop 'chain'
  if (is_fused) print '(a)', 'one rounding'
  if (.not. is_fused) print '(a)', 'two roundings'
contains
  real(dp) function reference(a)                     ! the same with twice the digits
    real(dp), intent(in) :: a(20)
    integer, parameter :: qp = selected_real_kind(30)
    real(qp) :: b(20), c
    integer :: i, k
    b(1:18) = real(a(1:18), qp)*a(2:19) - a(3:20)
    b(19:20) = a(19:20)
    c = 0
    do i = 1, 3
      do k = 1, 15, 2
        select case (k)
        case (3, 11)
          c = c*b(k) - b(k + 1)
        case (5, 13)
          c = b(k) - c*b(k + 1)
        case default
          c = c*b(k) + b(k + 1)
        end select
      end do
      c = c*b(17) + b(18) + b(19)*b(20)
    end do
    reference = real(c, dp)
  end function reference
end program processors
