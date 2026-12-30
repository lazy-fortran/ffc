! Conditional arguments with packed arrays, texts, nested conditions and absent ones
program conditional_arguments
  implicit none
  integer :: a(6), b(4), i, k
  integer, allocatable :: p(:), q(:)
  character(len=3) :: s
  character(len=6) :: t
  a = [(i, i = 1, 6)]
  b = 10*[(i, i = 1, 4)]
  do k = 1, 3
    call twice((k == 1 ? a(1:6:2) : k == 2 ? b : a(2:6:2)), (k == 2 ? 4 : 3))
  end do
  print *, a
  print *, b
  s = 'abc'
  t = 'defghi'
  do k = 1, 3
    call mark((k == 1 ? s : k == 2 ? t : .nil.))
  end do
  print *, s, ' ', t
  allocate (p(2))
  do k = 1, 2
    call fill((k == 1 ? p : q))
    print *, allocated(p), allocated(q)
  end do
  print *, p, q
  print *, count_of((size(p) > 5 ? .nil. : a(1:3))), count_of((size(p) > 1 ? .nil. : a(1:3)))
contains
  subroutine twice(x, n)
    integer, intent(in) :: n
    integer, intent(inout) :: x(n)
    x = 2*x
  end subroutine twice
  subroutine mark(x)
    character(len=*), intent(inout), optional :: x
    if (.not. present(x)) then
      print *, 'absent'
      return
    end if
    print *, len(x), x
    x(1:1) = '*'
  end subroutine mark
  subroutine fill(x)
    integer, allocatable, intent(inout) :: x(:)
    if (.not. allocated(x)) then
      allocate (x(3))
      x = 7
    else
      x = [x*0, 5]
    end if
  end subroutine fill
  integer function count_of(x)
    integer, intent(in), optional :: x(:)
    count_of = -1
    if (present(x)) count_of = size(x)
  end function count_of
end program conditional_arguments
