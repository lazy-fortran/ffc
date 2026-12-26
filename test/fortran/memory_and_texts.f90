! Arrays, records, texts and numbers in the forms that F1's own tests leave out.
module output
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: show, show_text, show_logical
contains
  recursive subroutine digits(n)                     ! of -n, so the smallest number has them too
    integer(int64), intent(in) :: n
    external :: put_byte
    if (n < -9) call digits(n/10)
    call put_byte(48 - int(mod(n, 10_int64)))
  end subroutine digits

  subroutine show(n)
    integer(int64), intent(in) :: n
    external :: put_byte
    if (n < 0) then
      call put_byte(45)
      call digits(n)
    else
      call digits(-n)
    end if
    call put_byte(10)
  end subroutine show

  subroutine show_text(text)
    character(len=*), intent(in) :: text
    external :: put_byte
    integer :: i
    call put_byte(91)
    do i = 1, len(text)
      call put_byte(ichar(text(i:i)))
    end do
    call put_byte(93)
    call put_byte(10)
  end subroutine show_text

  subroutine show_logical(answer)
    logical, intent(in) :: answer
    if (answer) call show_text('true')
    if (.not. answer) call show_text('false')
  end subroutine show_logical
end module output

module records
  use, intrinsic :: iso_fortran_env, only: int64
  use output, only: show, show_text
  implicit none
  private
  public :: list, point, open_list, append, total, fill, sum_of, reset, table, counter, next, length_of, use_memory

  type :: point
    integer :: x = 3
    logical :: is_set = .false.
    integer(int64) :: weight = -7
    character(len=3) :: name = 'ab'
  end type point

  type :: list
    integer :: count = 0
    type(point) :: last
    integer, allocatable :: value(:)
    type(point), allocatable :: place(:)
    integer :: fixed(4) = 9
  end type list

  integer :: counter = 5
  integer, parameter :: table(5) = [2, 3, 5, 7, 11]
  type(point) :: origin(2)

contains
  subroutine open_list(l)
    type(list), intent(inout) :: l
    allocate (l%value(1), l%place(2))
    call show(int(l%place(2)%x, int64))
    call show_text(l%place(1)%name)
    call show(origin(2)%weight)
  end subroutine open_list

  subroutine append(l, n)
    type(list), intent(inout) :: l
    integer, intent(in) :: n
    integer, allocatable :: larger(:)
    integer :: i
    if (l%count == size(l%value)) then
      allocate (larger(2*l%count))
      do i = 1, l%count
        larger(i) = l%value(i)
      end do
      call move_alloc(larger, l%value)
    end if
    l%count = l%count + 1
    l%value(l%count) = n
  end subroutine append

  function total(l) result(s)
    type(list), intent(in) :: l
    integer(int64) :: s
    integer :: i
    s = 0
    do i = l%count, 1, -1
      s = s*3 + l%value(i)
    end do
  end function total

  subroutine fill(a, n)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(a)
      a(i) = n*i
    end do
  end subroutine fill

  function length_of(a) result(n)
    integer, intent(in) :: a(:)
    integer :: n
    n = size(a)
  end function length_of

  subroutine use_memory(n)                           ! 20000 calls need more than there is if it is not freed
    integer, intent(in) :: n
    integer, allocatable :: a(:)
    allocate (a(n))
    a(n) = n
  end subroutine use_memory

  function sum_of(a) result(s)
    integer, intent(in) :: a(:)
    integer :: s, i
    s = 0
    do i = 1, size(a)
      s = 10*s + a(i)
    end do
  end function sum_of

  subroutine reset(p, n)
    type(point), intent(out) :: p
    integer, intent(out) :: n
    n = p%x + 1
  end subroutine reset

  function next() result(n)
    integer :: n
    integer, save :: calls = 100
    calls = calls + 1
    n = calls
  end function next
end module records

program memory_and_texts
  use, intrinsic :: iso_fortran_env, only: int64
  use output, only: show, show_text, show_logical
  use records, only: list, point, open_list, append, total, fill, sum_of, reset, table, counter, next, length_of, use_memory
  implicit none
  type(list) :: l
  type(point) :: p, q, many(3)
  integer, allocatable :: a(:)
  integer :: b(6), i, k, n
  integer(int64) :: big
  character(len=8) :: t
  character(len=1) :: c
  character(len=*), parameter :: words(3) = ['one  ', 'two  ', 'three']

  call open_list(l)
  do i = 1, 20
    call append(l, i*i - 50)
  end do
  call show(total(l))
  call show(int(size(l%value), int64))
  call show(int(l%fixed(4), int64))

  ! sections, also empty ones, and constant arrays as arguments
  allocate (a(7))
  call fill(a, 1)
  call show(int(sum_of(a(2:4)), int64))
  call show(int(sum_of(a(6:)), int64))
  call show(int(sum_of(a(:2)), int64))
  n = 5
  call show(int(sum_of(a(n:n - 3)), int64))
  call show(int(length_of(a(n:n - 3)), int64))
  do i = 1, 20000
    call use_memory(4000000)
  end do
  call fill(b(3:5), 7)
  call show(int(b(3) + 100*b(5), int64))
  call show(int(sum_of(table(4:)), int64))
  call show(int(size(a), int64) + sum_of(table))
  deallocate (a)
  call show_logical(allocated(a))
  allocate (a(0))
  call show_logical(allocated(a))
  call show(int(size(a), int64))

  ! records as a whole, intent(out)
  many(2)%x = 12
  many(2)%name = 'xyz'
  p = many(2)
  q = p
  p%x = 0
  call show(int(q%x, int64))
  call show_text(q%name)
  call reset(p, n)
  call show(int(n, int64))
  call show_text(p%name)
  call reset(many(2), many(3)%x)
  call show(int(many(3)%x + many(2)%x, int64))

  ! numbers
  big = 9223372036854775807_int64
  call show(big)
  call show(-big - 1)
  call show(ishft(-1_int64, -60))
  do k = -34, 34, 17
    call show(int(ishft(-5, k), int64))
    call show(ishft(-5_int64, 2*k))
  end do
  do k = -64, 64, 32                                 ! by exactly the size of a number, too
    if (abs(k) <= 32) call show(int(ishft(-5, k), int64))
    call show(ishft(-5_int64, k))
  end do
  call show(int(mod(-7, 3), int64) + (-7)/2*10)
  call show(int(ieor(iand(-2, 255), ior(8, 3)), int64))
  call show(max(3_int64, big/2, 5_int64) - min(4, abs(-9), 6))
  n = 7
  do i = n, 1, -2
    n = 1
    if (.true.) exit
  end do
  call show(int(i, int64))
  do i = 10, 1
  end do
  call show(int(i, int64))
  do i = 10, 1, -4
    n = n*2 + i
  end do
  call show(int(i, int64)*1000 + n)

  ! texts: overlapping parts, comparison with filling, search
  t = 'abcdefgh'
  t(3:8) = t(1:6)
  call show_text(t)
  t(1:5) = t(4:8)
  call show_text(t)
  t(2:) = 'x'
  call show_text(t)
  call show_logical(t == 'ax')
  call show_logical(t < 'ay')
  call show_logical('b' > t)
  call show_text(t(4:3))
  call show(int(len_trim(t)*100 + index('mississippi', 'issip')*10 + index('ab', 'abc'), int64))
  c = achar(200)
  call show(int(ichar(c), int64))
  do i = 1, 3
    call show_text(words(i)(1:len_trim(words(i))))
    select case (words(i)(:3))
    case ('a':'oz')
      call show_text('up to oz')
    case ('thr')
      call show_text('thr')
    case default
      call show_text('default')
    end select
  end do

  ! control
  outer: do i = 1, 5
    do k = 1, 5
      if (k == i) cycle outer
      if (i == 4) exit outer
      select case (10*i + k)
      case (:20)
        call show_text('small')
      case (31, 32)
        call show(int(10*i + k, int64))
      case (41:)
        call show_text('large')
      end select
    end do
  end do outer
  named: if (counter == 5) then
    if (next() + next() == 203) exit named
    call show_text('not here')
  end if named
  call show(int(next(), int64))
  k = 0
  do while (k < 3)
    k = k + 1
  end do
  if (k == 3 .eqv. .false.) stop 4
  stop 7
end program memory_and_texts
