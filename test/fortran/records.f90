! Records, components, initial values, assignment, intent(out), nested records, tables that grow.
module lists
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: list, entry_type, append, total, clear, limit
  integer, parameter :: limit = 3*4 - 2
  type :: point
    integer :: x = 1
    integer :: y = -2
  end type point
  type :: entry_type
    character(len=5) :: name = 'none'
    logical :: used = .true.
    integer(int64) :: weight = 5000000000_int64
    type(point) :: at
    integer :: numbers(3) = [7, -8, 9]
    character(len=1) :: letter = 'q'
  end type entry_type
  type :: list
    type(entry_type), allocatable :: item(:)
    integer :: count = 0
    character(len=3), allocatable :: tags(:)
  end type list
contains
  subroutine append(l, e)
    type(list), intent(inout) :: l
    type(entry_type), intent(in) :: e
    type(entry_type), allocatable :: more(:)
    integer :: i
    if (.not. allocated(l%item)) then
      allocate (l%item(1), l%tags(limit))
    end if
    if (l%count == size(l%item)) then
      allocate (more(2*l%count))
      do i = 1, l%count
        more(i) = l%item(i)
      end do
      call move_alloc(more, l%item)
    end if
    l%count = l%count + 1
    l%item(l%count) = e
    l%item(l%count)%at%x = l%item(l%count)%at%x + l%count
    l%tags(l%count) = e%name(2:4)
  end subroutine append
  recursive function total(l, n) result(r)
    type(list), intent(in) :: l
    integer, intent(in) :: n
    integer(int64) :: r
    r = 0
    if (n == 0) return
    r = l%item(n)%weight + l%item(n)%at%x*l%item(n)%numbers(n) + total(l, n - 1)
  end function total
  subroutine clear(e)
    type(entry_type), intent(out) :: e
    e%at%x = 4
  end subroutine clear
end module lists

module printing
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
contains
  recursive subroutine number(n)
    integer(int64), intent(in) :: n
    external :: put_byte
    if (n < 0) then
      call put_byte(ichar('-'))
      call number(-n)
      return
    end if
    if (n > 9) call number(n/10)
    call put_byte(ichar('0') + int(mod(n, 10_int64)))
  end subroutine number
  subroutine line(text, n)
    character(len=*), intent(in) :: text
    integer(int64), intent(in) :: n
    integer :: i
    external :: put_byte
    do i = 1, len(text)
      call put_byte(ichar(text(i:i)))
    end do
    call number(n)
    call put_byte(10)
  end subroutine line
  subroutine line32(text, n)
    character(len=*), intent(in) :: text
    integer, intent(in) :: n
    call line(text, int(n, int64))
  end subroutine line32
end module printing

program records
  use lists, only: list, record => entry_type, append, total, clear, limit
  use printing, only: line, say => line32
  implicit none
  type(list) :: all
  type(record) :: one, two(2)
  integer :: i, n(4) = 6
  character(len=4) :: words(3) = ['ab  ', 'cd''e', '    ']
  if (allocated(all%item)) stop 1
  call say(one%name, one%at%y)
  do i = 1, 3
    one%name = 'x' 
    one%name(3:3) = achar(ichar('a') + i)
    one%numbers(i) = i*100
    call append(all, one)
    call clear(one)
    call say(one%name, one%at%x)
  end do
  call line('total ', total(all, all%count))
  call say('size ', size(all%item))
  do i = 1, all%count
    call say(all%tags(i), all%item(i)%numbers(1) + all%item(i)%at%x)
    call say(all%item(i)%name(1:i), all%item(i)%numbers(3))
  end do
  two(2) = all%item(2)
  two(2)%at%y = 77
  call say(two(2)%name, two(2)%at%y + all%item(2)%at%y)
  call say(two(1)%name, two(1)%numbers(2))
  two(1) = two(2)
  call say(two(1)%name, two(1)%at%y)
  call say(words(2), n(1) + n(4) + limit)
  deallocate (all%item)
  if (allocated(all%item) .or. .not. allocated(all%tags)) stop 2
  allocate (all%item(2))
  call say(all%item(2)%name, all%item(2)%numbers(3))
end program records
