! Each way of a choice stores: to the same place, to different ones, in another order, or with a load behind the store
module ways
  implicit none
contains
  subroutine same_place(x, y, kind_of, largest)
    integer, intent(in) :: x(:), y(:)
    integer(1), intent(out) :: kind_of(:, :)
    integer, intent(inout) :: largest
    integer :: i, h
    do i = 1, size(x)
      h = max(0, x(i), y(i))
      if (h == 0) then
        kind_of(i, 2) = 0_1
      else if (h == x(i)) then
        kind_of(i, 2) = 1_1
      else if (h == y(i)) then
        kind_of(i, 2) = 2_1
      else
        kind_of(i, 2) = 3_1
      end if
      largest = max(largest, h)
    end do
  end subroutine same_place

  subroutine other_place(x, a)
    integer, intent(in) :: x(:)
    integer, intent(inout) :: a(:)
    integer :: i
    do i = 1, size(x)
      if (x(i) > 0) then
        a(2*i) = 1
      else if (x(i) < 0) then
        a(2*i - 1) = 2
      else
        a(2*i) = 3
      end if
    end do
  end subroutine other_place

  subroutine load_behind(x, a, seen)
    integer, intent(in) :: x(:)
    integer, intent(inout) :: a(:)
    integer, intent(out) :: seen(:)
    integer :: i
    do i = 1, size(x)
      if (x(i) > 0) then
        seen(i) = a(i)
        a(i) = x(i)
      else
        a(i) = -x(i)
        seen(i) = a(i)
      end if
    end do
  end subroutine load_behind

  subroutine numbers(x, r, d)
    integer, intent(in) :: x(:)
    real, intent(out) :: r(:)
    real(8), intent(out) :: d(:)
    integer :: i
    do i = 1, size(x)
      if (x(i) > 2) then
        d(i) = 2
        r(i) = x(i)*0.5
      else if (x(i) > 0) then
        d(i) = 1
        r(i) = x(i)
      else
        d(i) = 0
        r(i) = -1
      end if
    end do
  end subroutine numbers
end module ways

program stores_on_all_ways
  use ways
  implicit none
  integer, parameter :: n = 23
  integer :: x(n), y(n), a(2*n), b(n), seen(n), i, largest
  integer(1) :: kind_of(n, 2)
  real :: r(n)
  real(8) :: d(n)
  do i = 1, n
    x(i) = modulo(7*i, 11) - 5
    y(i) = modulo(5*i, 13) - 6
  end do
  kind_of = 9_1
  largest = -1
  call same_place(x, y, kind_of, largest)
  if (any(kind_of(:, 1) /= 9_1)) error stop 'another column'
  if (any((kind_of(:, 2) == 0_1) .neqv. (x <= 0 .and. y <= 0))) error stop 'no number above 0'
  if (any((kind_of(:, 2) == 1_1) .neqv. (x > 0 .and. x >= y))) error stop 'the first number'
  if (any((kind_of(:, 2) == 2_1) .neqv. (y > 0 .and. y > x))) error stop 'the second number'
  if (largest /= max(maxval(x), maxval(y))) error stop 'largest'
  a = 0
  call other_place(x, a)
  do i = 1, n
    if (a(2*i) /= merge(0, merge(1, 3, x(i) > 0), x(i) < 0)) error stop 'even place'
    if (a(2*i - 1) /= merge(2, 0, x(i) < 0)) error stop 'odd place'
  end do
  b = [(100 + i, i=1, n)]
  call load_behind(x, b, seen)
  if (any(b /= abs(x))) error stop 'stored'
  if (any(seen /= merge([(100 + i, i=1, n)], abs(x), x > 0))) error stop 'seen'
  call numbers(x, r, d)
  if (any(abs(d - merge(2, merge(1, 0, x > 0), x > 2)) > 0)) error stop 'real64'
  if (any(abs(r - merge(x*0.5, merge(real(x), -1.0, x > 0), x > 2)) > 0)) error stop 'real32'
end program stores_on_all_ways
