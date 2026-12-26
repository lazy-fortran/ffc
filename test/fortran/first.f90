module numbers
  implicit none
  private
  public :: factorial, put_number, put_line
contains
  recursive function factorial(n) result(f)
    integer, intent(in) :: n
    integer :: f
    f = 1
    if (n > 1) f = n*factorial(n - 1)
  end function factorial
  recursive subroutine put_number(n)
    integer, intent(in) :: n
    external :: put_byte
    if (n < 0) then
      call put_byte(45)
      call put_number(-n)
      return
    end if
    if (n > 9) call put_number(n/10)
    call put_byte(48 + mod(n, 10))
  end subroutine put_number
  subroutine put_line(text)
    character(len=*), intent(in) :: text
    external :: put_byte
    integer :: i
    do i = 1, len(text)
      call put_byte(ichar(text(i:i)))
    end do
    call put_byte(10)
  end subroutine put_line
end module numbers
program a
  use numbers, only: factorial, put_number, put_line
  implicit none
  integer, allocatable :: x(:)
  character(len=5) :: t
  integer :: i
  allocate (x(5))
  do i = 1, size(x)
    x(i) = factorial(i)
    call put_number(x(i))
    call put_line('')
  end do
  t = 'ab'
  call put_line(t)
  select case (x(3))
  case (6)
    call put_line('six')
  case default
    call put_line('other')
  end select
  deallocate (x)
end program a
