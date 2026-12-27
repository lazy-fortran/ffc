! Everything that F1 knows. The expected output comes from gfortran.
module store
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: node, list, start, append, limit, total, shared, large, weight, words, table
  integer, parameter :: half = 3, limit = 2*half - (4 - 2)
  integer(int64), parameter :: large = 9223372036854775807_int64, many = 4000000000_int64
  character(len=5), parameter :: words(3) = ['one  ', 'three', 'it''s ']
  integer, parameter :: table(limit) = [7, -8, half, 100000*300]
  integer :: shared = -5, untouched
  logical :: is_ready = .true.
  type :: point
    integer :: x, y
    character(len=3) :: tag
  end type point
  type, public :: list_end
    integer :: nothing
  end type list_end
  type :: node
    type(point) :: at, others(3)
    integer(int64) :: weight
    logical :: is_new
    character(len=1) :: letters(5)
  end type node
  type :: list
    type(node), allocatable :: item(:)
    integer :: count
  end type list
contains
  subroutine start(l, room)
    type(list), intent(inout) :: l
    integer, intent(in) :: room
    if (allocated(l%item)) deallocate (l%item)
    allocate (l%item(room))
    l%count = 0
    untouched = own(2)
  end subroutine start

  subroutine append(l, n)
    type(list), intent(inout) :: l
    type(node), intent(in) :: n
    type(node), allocatable :: larger(:)
    integer :: i
    if (l%count == size(l%item)) then
      allocate (larger(2*l%count))
      do i = 1, l%count
        larger(i) = l%item(i)
      end do
      call move_alloc(larger, l%item)
    end if
    l%count = l%count + 1
    l%item(l%count) = n
  end subroutine append

  function weight(l) result(r)
    type(list), intent(in) :: l
    integer(int64) :: r
    integer :: i
    r = many
    do i = 1, l%count
      if (l%item(i)%is_new) cycle
      r = r + l%item(i)%weight
    end do
  end function weight

  recursive function total(a) result(r)          ! calls itself with a section
    integer, intent(in) :: a(:)
    integer :: r
    r = 0
    if (size(a) == 0) return
    r = a(1) + total(a(2:size(a)))
  end function total

  function own(n) result(r)                      ! the main program has another one
    integer, intent(in) :: n
    integer :: r
    r = n + shared
    if (is_ready) r = r + 1
  end function own
end module store

program features
  use, intrinsic :: iso_fortran_env, only: int64
  use store, only: node, list, start, append, limit, total, &
    shared, large, weight, words, table          ! continued, with a comment
  implicit none
  external :: put_byte, get_byte
  type(list) :: all_nodes
  type(node) :: one
  integer :: i, j, k, numbers(10), type
  integer(int64) :: long
  logical :: yes
  character(len=6) :: name
  character(len=1) :: c
  integer, allocatable :: own_list(:), empty(:)

  call show('numbers')
  i = 17
  j = -5
  call number(i + j)
  call number(i - j*2)
  call number(i/j)
  call number(mod(i, j))
  call number(mod(j, 3))
  call number(-i + 2)
  call number(-(i - 20))
  call number(100000*10000 + 7)
  call number(abs(j) + abs(i))
  call number(min(i, j, 3))
  call number(max(i, j, 30))
  call number(iand(i, 24) + ior(1, 6) + ieor(5, 1))
  call number(ishft(1, 10) + ishft(i, -2))
  call number(ishft(-1, -28))
  call number(ishft(1, 31))
  call number(ishft(3, 32))
  call number(limit)
  call wide(large)
  call wide(-large - 1)
  call wide(ishft(-1_int64, -60))
  call wide(ishft(1_int64, 40) + i)
  call wide(ishft(1_int64, 64))
  long = 5000000000_int64
  call wide(long*3/7)
  call number(int(mod(long, 1000000007_int64)))
  call number(int(iand(long, 65535_int64)))
  long = i
  call wide(max(long, 0_int64))
  call wide(int(i, int64)*(large/20))

  call show('logical')
  yes = i > 3 .and. .not. j > 3
  call truth(yes)
  call truth(yes .eqv. .false.)
  call truth(yes .neqv. i == 0)
  call truth(i < 0 .or. i >= 17 .and. j /= 1)
  call truth(.not. (i <= 17))
  call truth(j < 0)

  call show('texts')
  name = 'abcdefghi'
  call show(name)
  name = 'xy'
  call show(name)
  call number(len(name))
  call number(len_trim(name))
  name(3:4) = 'z!'
  name(2:4) = name(1:3)
  call show(name)
  call show(name(2:len_trim(name)))
  call show(name(3:2))
  call number(index('where is it', 'is'))
  call number(index(name, '?'))
  call truth(name == 'xxyz')
  call truth('a' < 'b ' .and. 'a' == 'a  ' .and. 'ab' > 'a')
  call truth('b' <= 'a' .or. 'a' /= 'a')
  c = achar(ichar('a') + 2)
  call show(c)
  call number(ichar(c))
  call show(achar(65))
  call first_two('xyz')
  do i = 1, 3
    call show(words(i))
    call show(words(i)(2:3))
    call choose(words(i))
  end do
  call choose('')

  call show('arrays')
  do i = 1, size(numbers)
    numbers(i) = i*i
  end do
  call number(total(numbers))
  call number(total(numbers(3:5)))
  call number(total(numbers(5:4)))
  call number(total(table))
  numbers(numbers(2)) = -numbers(3)
  call number(numbers(4))
  call change(numbers(2:3), numbers(7), (numbers(8)))
  call number(numbers(2))
  call number(numbers(7))
  call number(size(numbers(2:9)))
  allocate (own_list(3), empty(0))
  own_list(3) = 4
  call number(own_list(3) + size(empty))
  call grow(own_list)
  call number(size(own_list))
  call number(own_list(5))
  call truth(allocated(own_list))
  deallocate (own_list)
  call truth(allocated(own_list))
  call twice()
  call twice()

  call show('records')
  call start(all_nodes, 1)
  do i = 1, 5
    one%at%x = i
    one%at%tag = 'tag'
    do j = 1, 3
      one%others(j)%y = 10*i + j
    end do
    one%weight = large/1000
    one%is_new = i > 2
    one%letters(5) = achar(ichar('a') + i)
    one%others(2) = one%at
    call append(all_nodes, one)
  end do
  call number(size(all_nodes%item))
  call number(all_nodes%item(4)%others(3)%y)
  call number(all_nodes%item(4)%others(2)%x)
  call show(all_nodes%item(4)%others(2)%tag(2:3))
  call show(all_nodes%item(3)%letters(5))
  call wide(weight(all_nodes))
  shared = shared + 1
  call number(own())
  type = 3
  call number(type)

  call show('loops')
  do i = 10, 1, -4
    call number(i)
  end do
  call number(i)
  do i = 5, 4
    call show('never')
  end do
  k = 0
  do
    k = k + 1
    if (k == 2) cycle
    if (k > 4) exit
    do j = 1, 9
      if (j == k) exit
    end do
    call number(10*k + j)
  end do
  do while (k > 0)
    k = k - 3
    if (k < 0) then
      call show('below')
    else if (k == 0) then
      call show('zero')
    else
      call sort_of(k)
    end if
  end do

  call show('input')
  call get_byte(i)
  do while (i >= 0)
    call put_byte(i)
    call get_byte(i)
  end do

contains
  function own() result(r)
    integer :: r
    r = 100 + shared
  end function own

  subroutine show(text)
    character(len=*), intent(in) :: text
    integer :: i
    do i = 1, len(text)
      call put_byte(ichar(text(i:i)))
    end do
    call put_byte(ichar('|'))
    call put_byte(10)
  end subroutine show

  recursive subroutine digits(n)                 ! n < 0
    integer(int64), intent(in) :: n
    if (n < -9) call digits(n/10)
    call put_byte(ichar('0') - int(mod(n, 10_int64)))
  end subroutine digits

  subroutine wide(n)
    integer(int64), intent(in) :: n
    if (n < 0) call put_byte(ichar('-'))
    if (n < 0) then
      call digits(n)
    else
      call digits(-n)
    end if
    call put_byte(10)
  end subroutine wide

  subroutine number(n)
    integer, intent(in) :: n
    call wide(int(n, int64))
  end subroutine number

  subroutine truth(is_true)
    logical, intent(in) :: is_true
    if (is_true) call show('true')
    if (.not. is_true) call show('false')
  end subroutine truth

  subroutine first_two(text)
    character(len=2), intent(in) :: text
    call show(text)
    call number(len(text))
  end subroutine first_two

  subroutine choose(text)
    character(len=*), intent(in) :: text
    select case (text)
    case ('one', 'two')
      call show('one or two')
    case ('three')
      call show('three')
    case default
      call show('other')
    end select
  end subroutine choose

  subroutine sort_of(n)
    integer, intent(in) :: n
    integer, parameter :: small = 1
    select case (n)
    case (small)
      call show('small')
    case (small + 1, small + 2)
      call show('middle')
      return
    end select
    call show('end of the procedure')
  end subroutine sort_of

  subroutine change(a, b, c)
    integer, intent(inout) :: a(:), b
    integer, intent(in) :: c
    a(1) = b + c
    b = -1
  end subroutine change

  subroutine grow(a)
    integer, allocatable, intent(inout) :: a(:)
    integer, allocatable :: larger(:)
    allocate (larger(2*size(a)))
    larger(5) = 55
    call move_alloc(larger, a)
  end subroutine grow

  subroutine twice()                             ! an allocatable variable starts empty every time
    integer, allocatable :: a(:)
    integer, parameter :: primes(3) = [2, 3, 5]
    if (allocated(a)) call show('wrong')
    allocate (a(2))
    a(1) = primes(2)
    a(2) = primes(3)
    call number(a(1) + a(2))
  end subroutine twice
end program features
