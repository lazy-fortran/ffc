! Loops with steps that are only known at run time, complex numbers that change their parts, and quotients with a divisor that stays the
! same, in vector lanes and in bundles. Small whole numbers, so that all results are exact
program steps_in_lanes
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  integer, parameter :: most = 40
  complex(real64), parameter :: i_ = (0, 1)
  complex(real64) :: a(0:4*most), b(0:4*most), w(0:6*most), c(0:8*most), d(0:8*most), t, u
  real(real64) :: r(-4*most:4*most), s(-4*most:4*most)
  real(real64), target :: x(most), y(most)
  integer :: n, step, k
  logical :: is_right
  is_right = .true.
  do k = 0, 4*most
    a(k) = cmplx(k, 2*k - 5, real64)
    b(k) = cmplx(3 - k, k + 7, real64)
  end do
  do k = 0, 6*most
    w(k) = cmplx(mod(k, 7) - 3, mod(k, 5) - 2, real64)
  end do
  do n = 0, most, 3
    do step = 0, 3
      c = -1
      call combine(n, step, w, a, b, c)
      do k = 0, n - 1
        t = w(k*step)*a(k) + w(2*k*step)*b(k)
        call expect(c(k) == t, 'combine', n, step)
      end do
      call expect(all(c(n:) == -1), 'behind combine', n, step)
    end do
    do step = 1, 4
      c = -1
      call spread_out(n, step, a, b, c)
      do k = 0, n - 1
        call expect(c(k*step) == a(k) - b(k), 'spread_out', n, step)
        c(k*step) = -1
      end do
      call expect(all(c == -1), 'between spread_out', n, step)
    end do
    do step = -4, 4
      do k = -4*most, 4*most
        r(k) = k
        s(k) = -1
      end do
      call move(n, step, r(0:), r(-4*most:), s(0:), s(-4*most:))
      do k = 0, n - 1
        if (step > 0) call expect(s(k*step) == 2*k*step + 1, 'move', n, step)
        if (step < 0) call expect(s(-4*most + (k - n + 1)*step) == 2*(-4*most + (k - n + 1)*step) + 1, 'move', n, step)
      end do
    end do
    c = -1
    d = -1
    call turn(n, a, b, c, d)
    do k = 0, n - 1
      t = a(k) - b(k)
      u = cmplx(aimag(t), -real(t), real64)
      call expect(c(4*k) == a(k) + u .and. c(4*k + 1) == a(k) - u .and. c(4*k + 2) == a(k) + b(k), 'turn', n, 4)
      call expect(c(4*k + 3) == -1 .and. d(k) == u, 'turn', n, 1)
    end do
  end do
  x = [(8*k, k=1, most)]
  y = 0
  call divide(x, y, x(1))
  call expect(all(y == [(k, k=1, most)]), 'divide', most, 1)
  x(3) = 4
  call divide(x, x, x(3))                            ! from the third one on by 1
  call expect(all(x(:3) == [2, 4, 1]) .and. all(x(4:) == [(8*k, k=4, most)]), 'divide in place', most, 1)
  if (is_right) print '(a)', 'steps in lanes are right'
contains
  subroutine expect(is_fine, what, n, step)
    logical, intent(in) :: is_fine
    character(len=*), intent(in) :: what
    integer, intent(in) :: n, step
    if (is_fine) return
    if (is_right) print '(2a,2(1x,i0))', what, ' is wrong for', n, step
    is_right = .false.
  end subroutine expect

  subroutine combine(n, step, w, a, b, c)            ! as in a Fourier transform: two counters with one common step
    integer, intent(in) :: n, step
    complex(real64), intent(in) :: w(0:*), a(0:*), b(0:*)
    complex(real64), intent(inout) :: c(0:*)
    integer :: k
    do k = 0, n - 1
      c(k) = w(k*step)*a(k) + w(2*k*step)*b(k)
    end do
  end subroutine combine

  subroutine spread_out(n, step, a, b, c)
    integer, intent(in) :: n, step
    complex(real64), intent(in) :: a(0:*), b(0:*)
    complex(real64), intent(inout) :: c(0:*)
    integer :: k
    do k = 0, n - 1
      c(k*step) = a(k) - b(k)
    end do
  end subroutine spread_out

  subroutine move(n, step, r, from_end, s, to_end)
    integer, intent(in) :: n, step
    real(real64), intent(in) :: r(0:*), from_end(0:*)
    real(real64), intent(inout) :: s(0:*), to_end(0:*)
    integer :: k
    if (step > 0) then
      do k = 0, n - 1
        s(k*step) = 2*r(k*step) + 1
      end do
    else
      do k = 0, n - 1
        to_end((k - n + 1)*step) = 2*from_end((k - n + 1)*step) + 1
      end do
    end if
  end subroutine move

  subroutine turn(n, a, b, c, d)                     ! -i*(a - b), with both signs
    integer, intent(in) :: n
    complex(real64), intent(in) :: a(0:*), b(0:*)
    complex(real64), intent(inout) :: c(0:*), d(0:*)
    complex(real64) :: t
    integer :: k
    do k = 0, n - 1
      t = a(k) - b(k)
      t = cmplx(aimag(t), -real(t), real64)
      c(4*k) = a(k) + t
      c(4*k + 1) = a(k) - t
      c(4*k + 2) = a(k) + b(k)
    end do
    do k = 0, n - 1
      d(k) = -i_*(a(k) - b(k))
    end do
  end subroutine turn

  subroutine divide(x, y, divisor)                   ! only a question at run time tells that the divisor stays the same
    real(real64), intent(in), target :: x(:), divisor
    real(real64), intent(inout), target :: y(:)
    integer :: k
    do k = 1, size(x)
      y(k) = x(k)/divisor
    end do
  end subroutine divide
end program steps_in_lanes
