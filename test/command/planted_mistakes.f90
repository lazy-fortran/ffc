! With -fcheck=all the program stops at the mistake whose number it is given. Number 0 has none
module planted
  implicit none
  type record
    integer :: values(3) = 7
  end type record
contains
  subroutine take_text(text, n)
    integer, intent(in) :: n
    character(len=n) :: text
    print *, text
  end subroutine take_text
  subroutine take_length(n, text)
    integer, intent(in) :: n
    character(len=*), intent(in) :: text
    character(len=n), allocatable :: copy
    allocate (copy, source=text)
    print *, copy
  end subroutine take_length
  subroutine take_number(x)
    real, intent(in) :: x(*)
    print *, x(1)
  end subroutine take_number
  subroutine take_last(a, n)
    integer, intent(in) :: n, a(*)
    print *, a(n)
  end subroutine take_last
  subroutine call_again(depth)
    integer, value :: depth
    if (depth > 0) call again(depth - 1)
  end subroutine call_again
  subroutine again(depth)
    integer, value :: depth
    call call_again(depth)
  end subroutine again
  subroutine change(i)
    integer :: i
    i = i + 1
  end subroutine change
end module planted
program planted_mistakes
  use planted
  implicit none
  character(len=8) :: word, number
  character(len=:), allocatable :: other
  character(len=3), pointer :: part
  integer, pointer :: table(:, :)
  integer, target :: row(10)
  character(len=8), target :: whole = 'abcdefgh'
  integer :: mistake, a(5), b(2, 3), i, k, zero
  real, allocatable :: x(:), y(:), nothing(:)
  real, pointer :: nowhere(:)
  type(record) :: r
  nowhere => null()
  call get_command_argument(1, number)
  read (number, *) mistake
  a = [1, 2, 3, 4, 5]
  b = 1
  word = 'abcdefgh'
  other = 'xy'
  allocate (x(3), y(4))
  x = 1
  y = 2
  k = 6
  zero = 0
  select case (mistake)
  case (0)
    a(1:5) = a(5:1:-1)
    a(k:5) = 0
    word(k:2) = 'x'
    call take_text(word(1:k), k)
    call take_last(a, k - 1)
    do i = 1, 3
      if (i == 2) cycle
    end do
    call call_again(0)
    x = y
    x(:) = x + y
    part => whole(k:8)
    print *, a, word, x, part, i, r%values(k - 3)
  case (1)
    a(k) = 1
  case (2)
    print *, a(zero)
  case (3)
    print *, b(1, k - 2)
  case (4)
    print *, r%values(k)
  case (5)
    x(k) = 1
  case (6)
    print *, word(zero:3)
  case (7)
    word(2:k + 3) = 'x'
  case (8)
    x(:) = y
  case (9)
    b(:, 1) = a(1:k - 3)
  case (10)
    call take_text(word(1:3), k)
  case (11)
    call take_number(nothing)
  case (12)
    call take_number(nowhere)
  case (13)
    call take_last(a, zero)
  case (14)
    call call_again(1)
  case (15)
    do i = 1, 3
      call change(i)
    end do
  case (16)
    do i = 1, 3, zero
      print *, i
    end do
  case (17)
    part => whole(1:k)
  case (18)
    print *, [word(1:k), other]
  case (19)
    print *, merge(word(1:k), other, k > 3)
  case (20)
    y = matmul(reshape(y, [2, 2]), x)
  case (21)
    table(1:3, 1:k) => row(::2)
  case (22)
    print *, repeat(word, k - 5)
  case (23)
    nothing = 1
  case (24)
    allocate (nothing(k), source=y)
  case (25)
    call take_length(k, word(1:3))
  case (26)
    allocate (nothing(k))
    allocate (nothing(k))
  end select
end program planted_mistakes
