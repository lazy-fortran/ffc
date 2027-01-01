! Choices between truths, and truths that are equal or not, in loops that do several rounds at once and in single rounds
program truths_in_lanes
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: n = 1003, forms = 7
  real(real32) :: x(n), y(n), z(n), w(n)
  real(real64) :: a(n), b(n), c(n), d(n)
  integer :: i, k
  do i = 1, n
    x(i) = mod(37*i, 101)/101.0
    y(i) = mod(53*i, 211)/211.0
  end do
  x(5) = huge(x)
  x(5) = 2*x(5) - 2*x(5)                             ! no number
  a = x
  b = y
  do k = 1, forms
    call choose_short(k, x, y, z)
    do i = 1, n                                      ! too short for lanes
      call choose_short(k, x(i:i), y(i:i), w(i:i))
    end do
    if (any(w /= z)) then
      print *, 'real32', k, count(w /= z)
      stop 1
    end if
    call choose_long(k, a, b, c)
    do i = 1, n                                      ! too short for lanes
      call choose_long(k, a(i:i), b(i:i), d(i:i))
    end do
    if (any(d /= c)) then
      print *, 'real64', k, count(d /= c)
      stop 1
    end if
    if (count(z > 1.5) < 50 .or. count(z > 1.5) > n - 50) stop 2
  end do
  print '(a)', 'truths are right'
contains
  subroutine choose_short(k, x, y, z)
    integer, intent(in) :: k
    real(real32), intent(in), contiguous :: x(:), y(:)
    real(real32), intent(out), contiguous :: z(:)
    integer :: i
    select case (k)
    case (1)
      do i = 1, size(x)
        z(i) = merge(1., 2., (x(i) > .5) .eqv. (y(i) < .3))
      end do
    case (2)
      do i = 1, size(x)
        z(i) = merge(1., 2., (x(i) > .5) .neqv. (y(i) < .3))
      end do
    case (3)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(x(i) > .5, y(i) < .3, x(i) + y(i) > .9))
      end do
    case (4)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(.true., y(i) < .3, x(i) + y(i) > .9))
      end do
    case (5)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(.false., y(i) < .3, x(i) + y(i) > .9))
      end do
    case (6)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(y(i) < .3, .true., x(i) + y(i) > .9))
      end do
    case (7)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(y(i) < .3, .false., x(i) + y(i) > .9))
      end do
    end select
  end subroutine choose_short
  subroutine choose_long(k, x, y, z)
    integer, intent(in) :: k
    real(real64), intent(in), contiguous :: x(:), y(:)
    real(real64), intent(out), contiguous :: z(:)
    integer :: i
    select case (k)
    case (1)
      do i = 1, size(x)
        z(i) = merge(1., 2., (x(i) > .5) .eqv. (y(i) < .3))
      end do
    case (2)
      do i = 1, size(x)
        z(i) = merge(1., 2., (x(i) > .5) .neqv. (y(i) < .3))
      end do
    case (3)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(x(i) > .5, y(i) < .3, x(i) + y(i) > .9))
      end do
    case (4)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(.true., y(i) < .3, x(i) + y(i) > .9))
      end do
    case (5)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(.false., y(i) < .3, x(i) + y(i) > .9))
      end do
    case (6)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(y(i) < .3, .true., x(i) + y(i) > .9))
      end do
    case (7)
      do i = 1, size(x)
        z(i) = merge(1., 2., merge(y(i) < .3, .false., x(i) + y(i) > .9))
      end do
    end select
  end subroutine choose_long
end program truths_in_lanes
