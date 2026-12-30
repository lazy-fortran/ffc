! Loops that read a place which stays the same, a(k), and write others. For each k, also one that the loop itself writes on its way:
! from then on it has the new number. The same steps, one per call, give the numbers to compare with
module steps
  implicit none
  integer, parameter :: dp = kind(1d0), n = 41
  type :: box
    real(dp), allocatable :: x(:)
    real(dp) :: factor
    integer :: shift
  end type box
contains
  subroutine all_at_once(a, b, k, first, last)
    real(dp), intent(inout) :: a(:)
    real(dp), intent(in) :: b(:)
    integer, intent(in) :: k, first, last
    integer :: i
    do i = first, last
      a(i) = a(i) - 2*a(k)*b(i)
    end do
  end subroutine all_at_once

  subroutine columns(a, k, j)                        ! elimination, j may be k
    real(dp), intent(inout) :: a(:, :)
    integer, intent(in) :: k, j
    integer :: i
    do i = 1, size(a, 1)
      a(i, j) = a(i, j) + a(i, k)*a(k, j)
    end do
  end subroutine columns

  subroutine in_box(c, whole)                        ! numbers of another size than what the loop writes
    type(box), intent(inout) :: c
    integer, intent(inout) :: whole(:)
    integer :: i
    do i = 1, size(c%x)
      c%x(i) = c%x(i)*c%factor + c%shift
    end do
    do i = 1, size(whole)
      whole(i) = whole(i) + c%shift*(whole(3) + 1)
    end do
  end subroutine in_box
end module steps

program fixed_places
  use steps
  implicit none
  real(dp) :: a(n), b(n), c(n), m(8, 8), r(8, 8)
  type(box) :: d
  integer :: whole(19), other(19), i, j, k, first, last, wrong
  wrong = 0
  b = [(mod(i, 3) - 1, i=1, n)]
  do k = 1, n
    do first = 1, 9, 4
      do last = n - 9, n, 3
        a = [(i, i=1, n)]
        c = a
        call all_at_once(a, b, k, first, last)
        do i = first, last
          call all_at_once(c, b, k, i, i)
        end do
        if (any(a /= c)) wrong = wrong + 1
      end do
    end do
  end do
  do j = 1, 8
    do k = 1, 8
      m = reshape([(mod(i, 7), i=1, 64)], [8, 8])
      r = m
      call columns(m, k, j)
      do i = 1, 8
        r(i, j) = r(i, j) + r(i, k)*r(k, j)
      end do
      if (any(m /= r)) wrong = wrong + 1
    end do
  end do
  d = box([(real(i, dp), i=1, 13)], 3.0_dp, 2)
  whole = [(i, i=1, 19)]
  other = whole
  call in_box(d, whole)
  do i = 1, 19
    other(i) = other(i) + 2*(other(3) + 1)
  end do
  if (any(d%x /= [(3.0_dp*i + 2, i=1, 13)])) wrong = wrong + 1
  if (any(whole /= other)) wrong = wrong + 1
  print '(a, i0, a)', 'fixed places: ', wrong, ' wrong'
end program fixed_places
