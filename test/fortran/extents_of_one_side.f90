! extents known on one side only
program extents_of_one_side
  implicit none
  real(8) :: p(5,3), want(5), q(7)
  integer :: k(4)
  p = 1; want = [2, 3, 4, 5, 6]; q = 9
  call add(p(:, 2), 1); if (any(p(:, 2) /= want) .or. any(p(:, 3) /= 1)) error stop 1
  call add(q(7:3:-1), 1); if (any(q(7:3:-1) /= want + 8) .or. any(q(1:2) /= 9)) error stop 2
  call maxes(q(1:3)); if (any(q(1:3) /= [9, 20, 14])) error stop 3
  call two(p(1:2, 1:3)); print *, p(1:2, :)
  print *, 'right'
contains
  subroutine add(x, j)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: j
    integer :: i
    x = x + [(real(i*j, 8), i=1, 5)]
  end subroutine
  subroutine maxes(x)
    real(8), intent(inout) :: x(:)
    real(8) :: y(3)
    y = [1, 20, 3]
    x = max(x, y)
  end subroutine
  subroutine two(x)
    real(8), intent(inout) :: x(:, :)
    integer :: m(2, 3)
    m = reshape([1, 2, 3, 4, 5, 6], [2, 3])
    x = merge(x, x, m > 0) + m
    where (m > 3) x = x + m - 4
  end subroutine
end program extents_of_one_side
