! Memory that is reached by two ways: a parent component and what it contains, an array that each round of a loop allocates again
module same_memory_m
  implicit none
  type :: base
    integer :: c(4)
  end type base
  type, extends(base) :: middle
    integer :: d(4)
  end type middle
  type, extends(middle) :: top
    integer :: e = 0
  end type top
contains
  subroutine by_parent()
    type(top) :: s
    integer :: x(4)
    x = [4, -7, 9, 2]
    s%c = x
    associate (w => s%base)
      w%c = 1 + 3*(s%c(4:1:-1) + 1)
    end associate
    print '(a, 4i5)', 'associate', s%c
    s%c = x
    s%middle%base%c = s%c(4:1:-1)
    print '(a, 4i5)', 'grandparent', s%c
    s%c = x
    s%c = s%middle%c(4:1:-1)
    print '(a, 4i5)', 'inherited', s%c
    s%d = x
    s%c = s%middle%d(4:1:-1)
    print '(a, 4i5)', 'other part', s%c
  end subroutine by_parent

  subroutine set(b, x)
    integer, intent(in) :: b(2)
    real(8), intent(inout) :: x(b(1))
    x(1) = 1.0d0 + b(2)
  end subroutine set
end module same_memory_m

program same_memory
  use same_memory_m
  implicit none
  integer :: b(2), i
  real(8) :: total
  call by_parent()
  b(1) = 4
  total = 0
  do i = 1, 3
    block
      real(8), allocatable :: d(:)
      b(2) = i
      allocate (d(4*i))
      call set(b, d)
      if (d(1) /= 1.0d0 + i) error stop 1
      total = total + d(1)
    end block
  end do
  print '(a, f6.1)', 'block', total
end program same_memory
