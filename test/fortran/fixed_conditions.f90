! Loops with a condition that stays the same in all rounds, and loops where it only looks so
module fixed_shapes
  implicit none
  type, abstract :: shape
    integer :: side = 0
  contains
    procedure(area_of), deferred :: area
  end type shape
  type, extends(shape) :: square
  contains
    procedure :: area => square_area
  end type square
  type, extends(shape) :: strip
    integer :: width = 2
  contains
    procedure :: area => strip_area
  end type strip
  type, extends(strip) :: frame
  contains
    procedure :: area => frame_area
  end type frame
  abstract interface
    function area_of(this, k) result(a)
      import :: shape
      class(shape), intent(in) :: this
      integer, intent(in) :: k
      integer :: a
    end function area_of
  end interface
  integer :: mode = 1, calls = 0
contains
  function square_area(this, k) result(a)
    class(square), intent(in) :: this
    integer, intent(in) :: k
    integer :: a
    a = this%side*this%side + k
  end function square_area

  function strip_area(this, k) result(a)
    class(strip), intent(in) :: this
    integer, intent(in) :: k
    integer :: a
    a = this%side*this%width - k
  end function strip_area

  recursive function frame_area(this, k) result(a)   ! not copied into the loop
    class(frame), intent(in) :: this
    integer, intent(in) :: k
    integer :: a
    calls = calls + 1
    a = k
    if (k > 0) a = this%area(k/2) + this%side
  end function frame_area

  function total_of(s, n) result(total)              ! one type for the whole loop
    class(shape), intent(in) :: s
    integer, intent(in) :: n
    integer :: total, i
    total = 0
    do i = 1, n
      total = total + s%area(i)
    end do
  end function total_of

  subroutine grow_up(s, n, total)                    ! the type changes in the loop
    class(shape), allocatable, intent(inout) :: s
    integer, intent(in) :: n
    integer, intent(out) :: total
    integer :: i
    total = 0
    do i = 1, n
      total = 3*total + s%area(i)
      if (i == 3) call replace(s)
    end do
  end subroutine grow_up

  subroutine replace(s)
    class(shape), allocatable, intent(inout) :: s
    integer :: side
    side = s%side + 1
    deallocate (s)
    allocate (strip :: s)
    s%side = side
  end subroutine replace

  recursive subroutine change_mode(k)
    integer, intent(in) :: k
    if (k > 100) call change_mode(k - 100)
    mode = mod(mode, 3) + 1
  end subroutine change_mode

  subroutine by_mode(x, kind, first, last, number)   ! fixed, with a way out of the middle
    integer, intent(in) :: x(:), kind
    integer, intent(out) :: first, last, number
    integer :: i
    first = 0
    last = -1
    number = 0
    do i = 1, size(x)
      select case (kind)
      case (1)
        first = first + x(i)
      case (2, 5:7)
        first = first - 2*x(i)
        if (x(i) == 9) exit
      case (3)
        if (x(i) < 4) cycle
        first = ieor(first, x(i))
      case default
        first = max(first, x(i))
      end select
      last = x(i) + kind
      number = number + 1
    end do
    number = number*1000 + i
  end subroutine by_mode

  function by_changing_mode(n) result(total)
    integer, intent(in) :: n
    integer :: total, i
    total = 0
    do i = 1, n
      if (mode == 1) then
        total = 2*total + i
      else if (mode == 2) then
        total = total - i
      else
        total = ieor(total, i)
      end if
      if (mod(i, 2) == 0) call change_mode(i)
    end do
  end function by_changing_mode

  subroutine count_down(n, limit, steps)             ! an argument that only this procedure changes, across calls
    integer, intent(inout) :: n
    integer, intent(in) :: limit
    integer, intent(out) :: steps
    integer :: i
    steps = 0
    do i = 1, limit
      call change_mode(i)
      n = n - mode
      if (n < 0) exit
      steps = steps + 1
    end do
  end subroutine count_down

  subroutine watched(n, p, total)                    ! a call changes this one through a pointer
    integer, intent(inout), target :: n
    integer, pointer, intent(out) :: p
    integer, intent(out) :: total
    integer :: i
    p => n
    total = 0
    do i = 1, 6
      total = 10*total + n
      call change_target(p, i)
    end do
  end subroutine watched

  subroutine pending(a, n, p, total)                 ! as if a transfer into a went on
    integer, intent(in) :: n
    integer, intent(inout), asynchronous :: a(n)
    integer, pointer, intent(in) :: p
    integer, intent(out) :: total
    integer :: i
    total = 0
    do i = 1, 6
      call change_target(p, i)
      total = 10*total + a(1)
    end do
  end subroutine pending

  subroutine described_here(n, m, a, b, total)       ! descriptors that the procedure makes at its start
    integer, value :: n
    integer, intent(in) :: m
    integer, intent(inout) :: a(n, 2:m)
    class(shape), intent(in), optional :: b(m)
    integer, intent(out) :: total
    integer :: c(n, 2), i
    c = 3
    n = 99
    total = 0
    do i = 1, 3
      call change_mode(i)
      total = 10*total + size(a) + ubound(a, 2) + size(c, 1)
      if (present(b)) total = total + size(b) + b(m)%side
    end do
  end subroutine described_here

  recursive subroutine change_target(p, k)
    integer, pointer, intent(in) :: p
    integer, intent(in) :: k
    if (k > 100) call change_target(p, k - 100)
    p = mod(p + k, 7)
  end subroutine change_target
end module fixed_shapes

program fixed_conditions
  use fixed_shapes
  implicit none
  class(shape), allocatable :: s
  integer, pointer :: p
  integer, target :: n, held(2)
  type(strip) :: strips(4)
  integer :: x(12), i, kind, first, last, number, total
  x = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]
  do i = 1, 6                                        ! each round of this loop has another type
    select case (mod(i, 3))
    case (0)
      s = frame(i, 3)
    case (1)
      s = square(i)
    case default
      s = strip(i, 5)
    end select
    print *, i, total_of(s, 4*i), calls
  end do
  s = square(3)
  call grow_up(s, 7, total)
  print *, total, s%side
  do kind = 1, 8
    call by_mode(x, kind, first, last, number)
    print *, kind, first, last, number
    call by_mode(x(12:1:-2), kind, first, last, number)
    print *, kind, first, last, number
  end do
  call by_mode(x(1:0), 2, first, last, number)
  print *, first, last, number
  print *, by_changing_mode(23), mode
  n = 40
  call count_down(n, 50, number)
  print *, n, number, mode
  n = 5
  call watched(n, p, total)
  print *, n, total
  held = 5
  p => held(1)
  call pending(held, 2, p, total)
  print *, held, total
  strips%side = [4, 5, 6, 7]
  call described_here(3, 4, x, total=total)
  print *, total
  call described_here(2, 3, x, strips, total)
  print *, total
end program fixed_conditions
