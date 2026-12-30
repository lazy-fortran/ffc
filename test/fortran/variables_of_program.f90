! Variables of the main program: seen by its procedures, the initial value of a pointer, DATA, NAMELIST, groups and threads
program variables_of_program
  implicit none
  integer :: i, total, seen, shared, first, second
  integer :: field(5), given(3), joined(2), box
  integer, target :: goal
  integer, pointer :: arrow => goal
  real(8) :: x, y
  complex :: z
  logical :: done
  character(4) :: word
  character(:), allocatable :: text
  integer, allocatable :: list(:)
  equivalence (first, joined(1)), (second, joined(2))
  common /group/ box
  namelist /names/ x, seen, field
  data given /3, 4, 5/, y /2.5d0/
  goal = 6
  arrow = arrow + 1
  total = 0
  do i = 1, 10
    total = total + i
    call count
  end do
  print '(9(i0, 1x))', i, total, seen, goal, given
  joined = [8, 9]
  box = 5
  call read_box
  print '(9(i0, 1x))', first, second, box
  word = 'abc'
  text = word//'d'
  list = [(i*i, i = 1, 4)]
  call change(list, x)
  done = .not. allocated(list)
  z = cmplx(x, y)
  print '(l1, 1x, a, 1x, 3f5.1)', done, text, z, y
  open (10, status='scratch')
  write (10, '(a)') '&names x = 4.5, field = 5*7, seen = 1 /'
  rewind (10)
  read (10, names)
  print '(f4.1, 6(1x, i0))', x, field, seen
  shared = 0
  !$omp parallel do reduction(+: shared)
  do i = 1, 100
    shared = shared + i
  end do
  print '(i0)', shared
  call twice(add)
  print '(i0)', total
contains
  subroutine count
    seen = i*total
  end subroutine count
  subroutine read_box
    integer :: inside
    common /group/ inside
    inside = inside + 1
  end subroutine read_box
  subroutine change(a, r)
    integer, allocatable, intent(inout) :: a(:)
    real(8), intent(out) :: r
    r = sum(a)
    deallocate (a)
  end subroutine change
  subroutine add
    total = total + 1
  end subroutine add
  subroutine twice(work)
    interface
      subroutine work
      end subroutine work
    end interface
    call work
    call work
  end subroutine twice
end program variables_of_program
