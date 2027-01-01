! Loops that read and write one array, each place with a counter of its own. A round may need what an earlier one has stored
module shifts
  implicit none
  integer, parameter :: dp = kind(1.0d0)
contains
  subroutine m5(u, n)                                ! u(i) from u(i - 5)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 1
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine m5

  subroutine m4(u, n)                                ! u(i) from u(i - 4)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 2
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine m4

  subroutine m3(u, n)                                ! u(i) from u(i - 3)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 3
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine m3

  subroutine m2(u, n)                                ! u(i) from u(i - 2)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 4
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine m2

  subroutine m1(u, n)                                ! u(i) from u(i - 1)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 5
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine m1

  subroutine p0(u, n)                                ! u(i) from u(i + 0)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 6
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p0

  subroutine p1(u, n)                                ! u(i) from u(i + 1)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 7
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p1

  subroutine p2(u, n)                                ! u(i) from u(i + 2)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 8
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p2

  subroutine p3(u, n)                                ! u(i) from u(i + 3)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 9
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p3

  subroutine p4(u, n)                                ! u(i) from u(i + 4)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 10
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p4

  subroutine p5(u, n)                                ! u(i) from u(i + 5)
    integer, intent(in) :: n
    real(dp), intent(inout), contiguous :: u(:)
    integer :: i, k
    k = 11
    do i = 6, n
      u(i) = 0.5_dp*u(k) + 1
      k = k + 1
    end do
  end subroutine p5

  subroutine slowly(u, n, d)                         ! one element after the other
    integer, intent(in) :: n, d
    real(dp), intent(inout), volatile :: u(:)
    integer :: i
    do i = 6, n
      u(i) = 0.5_dp*u(i + d) + 1
    end do
  end subroutine slowly

  subroutine check(u, right, d, n)
    real(dp), intent(in) :: u(:), right(:)
    integer, intent(in) :: d, n
    if (all(u == right)) return
    print *, 'wrong with shift', d, 'up to', n
    error stop
  end subroutine check
end module shifts

program shifted_in_lanes
  use shifts
  implicit none
  real(dp), allocatable :: u(:), r(:), v(:), w(:)
  complex(dp), allocatable :: z(:), y(:)
  integer :: n, i
  do n = 5, 45
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call m5(u, n); call slowly(r, n, -5); call check(u, r, -5, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call m4(u, n); call slowly(r, n, -4); call check(u, r, -4, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call m3(u, n); call slowly(r, n, -3); call check(u, r, -3, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call m2(u, n); call slowly(r, n, -2); call check(u, r, -2, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call m1(u, n); call slowly(r, n, -1); call check(u, r, -1, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p0(u, n); call slowly(r, n, 0); call check(u, r, 0, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p1(u, n); call slowly(r, n, 1); call check(u, r, 1, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p2(u, n); call slowly(r, n, 2); call check(u, r, 2, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p3(u, n); call slowly(r, n, 3); call check(u, r, 3, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p4(u, n); call slowly(r, n, 4); call check(u, r, 4, n)
    u = [(real(i*i, dp), i = 1, 50)]; r = u
    call p5(u, n); call slowly(r, n, 5); call check(u, r, 5, n)
    v = [(real(i, dp), i = 1, n)]; w = 2*v; r = v
    do i = 1, 3                                      ! whole allocatable arrays on both sides
      v = v + 0.5_dp*w
      w = v - w
    end do
    call check(v, 3*r, 0, n)
    call check(w, r, 0, n)
    z = cmplx(r, -r, dp); y = z
    z = z + (0, 2)*y
    call check(real(z), 3*r, 0, n)
    call check(aimag(z), r, 0, n)
  end do
  print '(a)', 'shifts are right'
end program shifted_in_lanes
