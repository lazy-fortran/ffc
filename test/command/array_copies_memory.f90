! Copies of arrays whose elements have allocatable components: each statement gives back what it took. The memory of the program is
! measured, because values alone do not show a lost copy.
module copies
  implicit none
  type :: data
    real(8), allocatable :: v(:)
  end type data
contains
  function memory() result(size)                     ! in kB, 0 where /proc does not exist
    integer :: size, unit, status
    character(len=80) :: line
    size = 0
    open (newunit=unit, file='/proc/self/status', status='old', action='read', iostat=status)
    if (status /= 0) return
    do
      read (unit, '(a)', iostat=status) line
      if (status /= 0) exit
      if (line(1:6) == 'VmRSS:') read (line(7:20), *) size
    end do
    close (unit)
  end function memory

  subroutine see(x)
    type(data), intent(in) :: x(:)
    if (x(1)%v(5) /= 1) stop 1
  end subroutine see

  elemental function same(x) result(y)
    type(data), intent(in) :: x
    type(data) :: y
    y = x
  end function same

  subroutine copy(k)
    integer, intent(in) :: k
    type(data) :: b(2), a(4)
    type(data), allocatable :: g(:)
    integer :: i
    allocate (b(1)%v(50000))
    b(1)%v = 1
    a(1:2) = b
    select case (k)
    case (1)
      a(3:4) = b(1:2)
    case (2)
      a([1, 2]) = b
    case (3)
      g = b
      if (g(1)%v(7) /= 1) stop 2
    case (4)
      g = [b(1), b(2)]
      g = [b, g]
      if (size(g) /= 4) stop 3
      if (g(3)%v(7) /= 1) stop 4
    case (5)
      a(4:1:-1) = a
      if (.not. allocated(a(4)%v) .or. allocated(a(1)%v)) stop 5
      if (a(4)%v(9) /= 1) stop 6
    case (6)
      a(2:3) = a(1:2)
      if (a(2)%v(9) /= 1 .or. a(1)%v(9) /= 1) stop 7
    case (7)
      a(1:2) = (b)
    case (8)
      where ([.true., .false.]) a(1:2) = b
    case (9)
      where ([.true., .false., .false., .true.]) a = a(4:1:-1)
      if (allocated(a(1)%v) .or. .not. allocated(a(4)%v)) stop 8
    case (10)
      forall (i = 1:2) a(i) = a(3 - i)
      if (allocated(a(1)%v) .or. .not. allocated(a(2)%v)) stop 9
    case (11)
      call see([b(1), b(2)])
    case (12)
      call see((b))
    case (13)
      call see(b([1, 2]))
    case (14)
      call see(same(b))
    case (15)
      allocate (g, source=[b, b])
      if (g(3)%v(7) /= 1) stop 10
    case (16)
      a(1:2) = b(1)
      if (a(2)%v(7) /= 1) stop 11
    end select
  end subroutine copy
end module copies

program array_copies_memory
  use copies, only: copy, memory
  implicit none
  integer :: k, i, before
  do k = 1, 16
    call copy(k)
    before = memory()
    do i = 1, 40                                     ! a lost copy each time: 16 MB
      call copy(k)
    end do
    if (memory() - before > 4000) then
      print '(a, i0)', 'memory is lost in case ', k
      stop 12
    end if
  end do
end program array_copies_memory
