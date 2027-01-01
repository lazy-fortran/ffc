! Contained procedures read and change variables of their hosts in loops and through recursion
module host_variables_in_loops_m
  implicit none
contains

  subroutine fill(n, is_turned, a, b)
    integer, intent(in) :: n
    logical, intent(in) :: is_turned
    real, intent(in) :: a(n, n)
    real, intent(out) :: b(n)
    integer :: last, used
    logical :: is_other
    real, allocatable :: kept(:)
    last = n + 1
    used = 0
    is_other = is_turned
    allocate (kept(1))
    kept = 0
    call copy(1, b)
    if (used /= n) error stop 1
    if (size(kept) /= n + 1) error stop 2
  contains
    function value_at(i, j) result(x)
      integer, intent(in) :: i, j
      real :: x
      if (is_other) then
        x = a(last - j, i)
      else
        x = a(i, j)
      end if
    end function value_at

    subroutine copy(column, p)
      integer, intent(in) :: column
      real, intent(out) :: p(*)
      integer :: i
      do i = 1, n
        p(i) = value_at(i, column)
        call count_one()
        if (i == 3) call turn()                      ! the values behind it come from elsewhere
        kept(size(kept)) = p(i)
      end do
    end subroutine copy

    subroutine count_one()
      used = used + 1
      kept = [kept, real(used)]
    end subroutine count_one

    subroutine turn()
      is_other = .not. is_other
      last = last - 1
    end subroutine turn
  end subroutine fill

  subroutine set_parts(n, total)                     ! some numbers of an address are known, which ones depends on the loops
    integer, intent(in) :: n
    real, intent(out) :: total
    integer :: small, other
    real :: x(5, 8)
    small = n
    other = 2*n
    x = 1
    call set_rows()
    total = sum(x) + 1000*small + 10000*other
  contains
    subroutine set_rows()
      integer :: j
      do j = 1, n
        x(2, j) = x(3, j) + j
        x(1, j) = 0
      end do
    end subroutine set_rows
  end subroutine set_parts

  subroutine set_all(total)
    real, intent(out) :: total
    real :: x(10)
    x = 0
    call add_one()
    total = x(1)
  contains
    subroutine add_one()
      integer :: i
      do i = 1, 10
        x(i) = x(i) + 1
      end do
      call use_third()
    end subroutine add_one

    subroutine use_third()
      x(1) = x(3)*10
    end subroutine use_third
  end subroutine set_all

  recursive subroutine nest(depth, outer, total)
    integer, intent(in) :: depth
    interface
      subroutine outer()
      end subroutine outer
    end interface
    integer, intent(inout) :: total
    integer :: own, i
    own = depth
    do i = 1, 3
      call outer()                                   ! changes the variable of the call before this one
      call change()
    end do
    if (own /= depth + 30) error stop 3
    if (depth > 0) call nest(depth - 1, change, total)
    total = 100*total + own
  contains
    subroutine change()
      own = own + 10
    end subroutine change
  end subroutine nest

  subroutine add_up(n, x, total)                     ! the address of an argument, which the contained procedure reads
    integer, intent(in) :: n
    real, intent(in) :: x(*)
    real, intent(out) :: total
    total = 0
    call add_rest()
  contains
    subroutine add_rest()
      integer :: i
      do i = 1, n
        total = total + x(i)
      end do
    end subroutine add_rest
  end subroutine add_up

  subroutine nothing()
  end subroutine nothing
end module host_variables_in_loops_m

program host_variables_in_loops
  use host_variables_in_loops_m
  implicit none
  integer :: i, j, total
  real :: a(5, 5), b(5), s
  a = reshape([((10*i + j, i=1, 5), j=1, 5)], [5, 5])
  call fill(5, .false., a, b)
  if (any(abs(b - [11, 21, 31, 44, 45]) > 0)) error stop 4         ! last = 5: a(4, 4), a(4, 5)
  call fill(5, .true., a, b)
  if (any(abs(b - [51, 52, 53, 41, 51]) > 0)) error stop 5
  call add_up(5, b, s)
  if (abs(s - 248) > 0) error stop 7
  call set_parts(4, s)
  if (abs(s - (36 + 10 + 4000 + 80000)) > 0) error stop 8
  call set_all(s)
  if (abs(s - 10) > 0) error stop 9
  total = 0
  call nest(2, nothing, total)
  if (total /= 306162) error stop 6
end program host_variables_in_loops
