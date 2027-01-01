! Loops that have to take several numbers at once: the test looks for such products in the code of each procedure
module lanes_of_sections
  implicit none
  integer, parameter :: dp = kind(1d0)
  type :: node
    real(dp), allocatable :: v(:, :)
  end type node
contains
  subroutine rows(b, w, m, first)                    ! the distance of the elements of b is known only at run time
    real(dp), intent(inout) :: b(:)
    real(dp), intent(in) :: w(:), m(6)
    integer, intent(in) :: first
    integer :: i, k
    k = first
    do i = 1, size(w)
      b(k:k + 5) = b(k:k + 5) + w(i)*m
      k = k + 6
    end do
  end subroutine rows

  subroutine sixes(s, g, w)                          ! the declaration gives the number of elements, also to a thread: 4 + 2,
                                                     ! or six sums that stay in registers
    real(dp), intent(inout) :: s(:)
    real(dp), allocatable, intent(in) :: g(:, :)
    real(dp), intent(in) :: w(:)
    real(dp) :: row(6, size(s))
    integer :: i, k
    !$omp parallel do private(row, i)
    do k = 1, size(s)
      row(:, k) = 0
      do i = 1, size(w)
        row(:, k) = row(:, k) + w(i)*g(:, i)
      end do
      s(k) = s(k) + row(1 + mod(k, 6), k)
    end do
  end subroutine sixes

  subroutine parts(s, t, f)                          ! the function gives an array with a descriptor of its own
    type(node), intent(inout) :: s(:)
    real(dp), intent(in) :: t(:, :), f
    integer :: i
    do i = 1, size(s)
      s(i)%v = s(i)%v + f*changed(t, i)
    end do
  end subroutine parts

  function changed(t, i) result(r)
    real(dp), intent(in) :: t(:, :)
    integer, intent(in) :: i
    real(dp), allocatable :: r(:, :)
    integer :: k
    allocate (r(size(t, 1), size(t, 2)))
    do k = 1, size(t, 2)
      r(:, k) = t(:, size(t, 2) - k + 1)
      if (sum(r(:, k)) > i) r(1, k) = 0
      if (k > 1) r(1, k) = r(1, k) + r(1, k - 1)
    end do
    if (i > 1000) print *, r
  end function changed
end module lanes_of_sections
