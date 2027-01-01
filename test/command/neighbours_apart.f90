! Neighbouring places of step 2 and 3, stored with other accesses between them: some are separate in every round, others meet
module neighbours
  implicit none
  integer, parameter :: dp = kind(1d0)
contains
  subroutine both(u, e, n)
    integer, intent(in) :: n
    real(dp), intent(inout) :: u(0:, 0:)
    real(dp), intent(in) :: e(0:, 0:)
    integer :: i, j
    do j = 0, n - 1
      do i = 0, n - 1
        u(2*i, 2*j) = u(2*i, 2*j) + e(i, j)
        u(2*i + 1, 2*j) = u(2*i + 1, 2*j) + 0.5_dp*(e(i, j) + e(i + 1, j))
        u(2*i, 2*j + 1) = u(2*i, 2*j + 1) - 0.5_dp*(e(i, j) + e(i, j + 1))
        u(2*i + 1, 2*j + 1) = u(2*i + 1, 2*j + 1) + 0.25_dp*(e(i, j) + e(i + 1, j) + e(i, j + 1) + e(i + 1, j + 1))
      end do
    end do
  end subroutine both
  subroutine chained(a, n)                           ! each second store reads what the first one wrote
    integer, intent(in) :: n
    real(dp), intent(inout) :: a(:)
    integer :: i
    do i = 1, n
      a(2*i) = a(2*i) + 1
      a(2*i + 1) = a(2*i) + a(2*i + 1)
    end do
  end subroutine chained
  subroutine crossing(a, n)                          ! a(2*i + 2) of a later round stands between
    integer, intent(in) :: n
    real(dp), intent(inout) :: a(:)
    integer :: i
    do i = 1, n
      a(2*i) = a(2*i) + 1
      a(2*i + 1) = 2*a(2*i + 2)
      a(2*i - 1) = a(2*i - 1) + a(2*i + 1)
    end do
  end subroutine crossing
  subroutine threes(a, b, n)
    integer, intent(in) :: n
    real(dp), intent(inout) :: a(:), b(:)
    integer :: i
    do i = 1, n
      a(3*i) = a(3*i) + b(i)
      b(i) = a(3*i + 1)
      a(3*i + 1) = a(3*i + 1)*2 - a(3*i + 2)
    end do
  end subroutine threes
  subroutine behind(a, b, c, n)                      ! a(2*i - 2) is what the round before wrote
    integer, intent(in) :: n
    real(dp), intent(inout) :: a(:), b(:)
    real(dp), intent(in) :: c(:)
    integer :: i
    do i = 2, n
      a(2*i) = c(i)*3 + 1
      b(i) = a(2*i - 2) + c(i)
      a(2*i + 1) = c(i)*5 - 2
    end do
  end subroutine behind
  subroutine rewritten(a, c, n)                      ! a(2*i) is written again behind its neighbour's round
    integer, intent(in) :: n
    real(dp), intent(inout) :: a(:)
    real(dp), intent(in) :: c(:)
    integer :: i
    do i = 2, n
      a(2*i) = c(i)*3 + 1
      a(2*i - 2) = c(i)*7 - 3
      a(2*i + 1) = c(i)*5 - 2
    end do
  end subroutine rewritten
  subroutine refine(u, v, e, n)                      ! as from a coarse grid to a fine one
    integer, intent(in) :: n
    real(dp), intent(inout) :: u(0:2*n + 1), v(0:2*n + 1)
    real(dp), intent(in) :: e(0:n)
    integer :: i
    do i = 0, n - 1
      u(2*i) = u(2*i) + e(i)
      v(2*i) = v(2*i) + 0.5_dp*(e(i) + e(i + 1))
      u(2*i + 1) = u(2*i + 1) + 0.5_dp*(e(i) + e(i + 1))
      v(2*i + 1) = v(2*i + 1) - 0.25_dp*(e(i) - e(i + 1))
    end do
  end subroutine refine
  subroutine widen(u, e, n)                          ! a whole store of other numbers between the two
    integer, intent(in) :: n
    real(dp), intent(inout) :: u(0:3*n + 2), e(0:n)
    integer :: i
    do i = 0, n - 1
      u(3*i) = u(3*i)*2 + e(i)
      u(3*i + 2) = u(3*i + 2) - 3
      e(i) = 2*e(i) + 1
      u(3*i + 1) = u(3*i + 1)*3 - e(i)
    end do
  end subroutine widen
end module neighbours
program neighbours_apart
  use neighbours
  implicit none
  integer, parameter :: n = 23
  real(dp) :: u(0:2*n, 0:2*n), e(0:n, 0:n), a(3*n + 5), b(n)
  integer :: i, j
  u = reshape([(mod(i*7, 31), i=1, size(u))], shape(u)); e = reshape([(mod(i*5, 17), i=1, size(e))], shape(e))
  call both(u, e, n); print '(6f12.4)', [((u(i, j)*(i + 1), i=0, 2*n), j=0, 2*n)]
  a = [(mod(i*7, 31), i=1, size(a))]; b = [(mod(i*5, 17), i=1, size(b))]
  call chained(a, n); print '(6f12.1)', a
  call crossing(a, n); print '(6f12.1)', a
  call threes(a, b, n); print '(6f12.1)', a, b
  call behind(a, b, e(:, 3), n); print '(6f12.1)', a, b
  call rewritten(a, e(:, 5), n); print '(6f12.1)', a
  call refine(u(:, 1), u(:, 4), e(:, 2), n); print '(6f12.3)', u(:, 1), u(:, 4)
  call widen(a, e(:, 7), n); print '(6f12.1)', a, e(:, 7)
end program neighbours_apart
