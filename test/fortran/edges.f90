! Cases that were wrong or refused once: filled constants, the smallest number, zeros, comments in a statement.
module start
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  character(len=5), parameter :: short = 'ab'
  character(len=5) :: from_constant = short
  character(len=4) :: quoted(2) = ['it''s', 'x   ']
  integer, parameter :: zeros(2) = 0, low = -2147483647 - 1
  integer(int64), parameter :: kind_value = int64
end module start
program edges
  use, intrinsic :: iso_fortran_env, only: int64
  use start, only: from_constant, quoted, zeros, low, kind_value
  implicit none
  external :: put_byte
  integer :: i, x
  integer(int64) :: y
  character(len=1) :: c
  call show(from_constant)
  call show(quoted(1))
  call show(quoted(2))
  x = -5
  if (x - low > 0) call show('small')
  if (x - low < 0) call show('wrong')
  y = 0
  y = y - low
  if (y > 0) call show('minus')
  y = -int(low, int64)
  if (y > 0) call show('sign')
  if (kind_value == 8) call show('kind')
  x = zeros(1) + & ! a comment

      ! another one
      zeros(2) + &
      7
  if (x == 7) call show('seven')
  do i = 1, 3
    c = ' '
    if (i == 2) c = 'b'
    if (i == 3) c = 'c'
    select case (c)
    case ('')
      call show('space')
    case ('b')
      call show('b')
    case default
      call show('other')
    end select
  end do
contains
  subroutine show(text)
    character(len=*), intent(in) :: text
    integer :: k
    do k = 1, len(text)
      call put_byte(ichar(text(k:k)))
    end do
    call put_byte(ichar('|'))
  end subroutine show
end program edges
