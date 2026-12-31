! Masks that call functions in forall and where, and masks of minloc given by position
module masks_m
  implicit none
  type :: number_t
    integer :: value = 20
    integer, allocatable :: memory(:)
  end type number_t
contains
  pure function made(i) result(two)
    integer, intent(in) :: i
    type(number_t), allocatable :: two(:)
    allocate (two(2))
    two%value = i
    allocate (two(1)%memory(2), two(2)%memory(2))
  end function made

  pure integer function first(two)
    type(number_t), intent(in) :: two(2)
    first = two(1)%value
  end function first

  pure integer function smaller(two)
    integer, intent(in) :: two(2)
    smaller = min(two(1), two(2))
  end function smaller
end module masks_m

program masks_for_all_indices
  use masks_m
  implicit none
  integer :: b(4, 2), a(4) = [3, 1, 2, 0], i, k(1)
  type(number_t), allocatable :: x(:, :)

  b = 0
  forall (i = 1:4, smaller([i, 9]) <= 3)
    where (b(i, :) == 0) b(i, :) = i
  end forall
  if (any(b /= reshape([1, 2, 3, 0, 1, 2, 3, 0], [4, 2]))) error stop 1

  b = 0
  forall (i = 1:4, first(made(i)) <= 3)
    where (b(i, :) == first(made(0))) b(i, :) = i
  end forall
  if (any(b /= reshape([1, 2, 3, 0, 1, 2, 3, 0], [4, 2]))) error stop 2

  allocate (x(4, 2))
  do i = 1, 4
    x(i, :)%value = 100*i
  end do
  forall (i = 1:4, first(made(i)) <= 3)
    where (x(first(made(i)), :)%value == first(made(100))) x(i, :) = x(i + 1, :)
  end forall
  if (any(x(:, 1)%value /= [200, 200, 300, 400])) error stop 3

  k = minloc(a, a > 0, 8)
  if (k(1) /= 2) error stop 4
  k = maxloc(a, a < 3, 8)
  if (k(1) /= 3) error stop 5
  k = minloc(a, a > 0)
  if (k(1) /= 2) error stop 6
  print '(a)', 'pass'
end program masks_for_all_indices
