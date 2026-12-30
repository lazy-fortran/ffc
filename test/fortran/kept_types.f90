!$fo language(gnu)
! transfer to the type of a class object, lengths of texts without their values, absent texts of max and min, a named forall
! with a mask, lists without values, a comma behind the control list of READ, PAUSE
module kinds_of_objects
  implicit none
  type :: point
    integer :: i = 0
  end type point
  type, extends(point) :: point_3d
    integer :: j = 5
  end type point_3d
end module kinds_of_objects

program kept_types
  use kinds_of_objects
  implicit none
  class(point), allocatable :: c
  type(point) :: x
  type(point_3d) :: y
  integer :: i, n(3)
  real :: a(5) = [1.0, -1.0, 2.0, 0.0, 3.0]
  character(len=2*storage_size(y)/8) :: line
  character(len=4) :: words(4) = ['one ', 'two ', 'six ', 'ten ']
  character(len=4), pointer :: none(:) => null()
  x%i = 4
  allocate (c)
  c = transfer(x, c)
  print *, c%i
  c%i = 7
  x = transfer(c, x)
  print *, x%i
  y%i = 11
  y%j = 12
  deallocate (c)
  allocate (point_3d :: c)
  c = transfer(y, c)
  select type (c)
  type is (point_3d)
    print *, c%i, c%j
  class default
    print *, 'another type'
  end select
  fa: forall (i = 1:5, a(i) > 0)
    a(i) = 9
  end forall fa
  print *, a
  line = 'text'
  print *, len(line), line
  call lengths(words, 2)
  call given(none)
  call given(null(none))
  call largest('az    ', 'gee   ')
  call largest('az    ', 'gee   ', 'b     ', 'zz    ')
  print *, [[integer ::], [real ::], [1], [real ::]]
  print *, [[integer ::], [real ::], ['ABC'], [real ::]]//'DEF'
  open (77, status='scratch')
  write (77, '(3i4)'), 1, 2, 3
  rewind (77)
  read (77, '(3i4)'), n
  print *, n
  pause 'the input ends here'
  print *, 'not reached'
contains
  subroutine lengths(c, m)
    character(len=*), intent(in) :: c(:)
    integer, intent(in) :: m
    character(len=len(reshape(c, [m, m]))) :: s
    character(len=len(spread(c, 1, m)) + len(cshift(c, 1))) :: t
    print *, len(s), len(t)
  end subroutine lengths
  subroutine given(p)
    character(len=*), pointer, intent(in) :: p(:)
    print *, associated(p), len(p)
  end subroutine given
  subroutine largest(a, b, c, d)
    character(len=*), optional, intent(in) :: a, b, c, d
    print *, max(a, b), min(b, a, d, c), max(a, b, c), max(a, b, c, d)
  end subroutine largest
end program kept_types
